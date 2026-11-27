import logging
import multiprocessing as mp   # parallel self-play
import os
import time
from random import shuffle

import numpy as np

from agents.Group004.training.trainer import Trainer
from agents.Group004.training.buffer import ReplayBuffer
from agents.Group004.training.config import get_config
from agents.Group004.training.selfplay import run_selfplay, run_selfplay_parallel, _init_worker
from agents.Group004.training.config import cpu_threads
import torch
import argparse
import csv
import json
from dataclasses import fields

from agents.Group004.net import HexNet
from agents.Group004.training.config import CONFIGS, Config

log = logging.getLogger(__name__)

# file names inside cfg.run_dir
CHECKPOINT = "checkpoint.pt"   # net + optimizer, for resuming
BUFFER = "buffer.npz"
STATE = "state.json"           # last completed round + the config used
LOG_CSV = "log.csv"
BEST = "best.pt"               # slim {"net", "config"}: what the agent loads


# ---------------------------------------------------------------- command line

def parse_args(argv=None):
    """--config NAME, --resume, and any number of --set field=value overrides."""
    p = argparse.ArgumentParser(description="AlphaZero-style training loop for Hex")
    p.add_argument("--config", required=True, choices=sorted(CONFIGS))
    p.add_argument("--resume", action="store_true", help="continue from cfg.run_dir")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="override one config field, e.g. --set sims=400 (repeatable)")
    args = p.parse_args(argv)
    args.overrides = parse_overrides(args.set)
    return args


_TRUE, _FALSE = {"true", "1", "yes", "on"}, {"false", "0", "no", "off"}


def parse_overrides(pairs):
    """['sims=400', 'device=cpu'] -> {'sims': 400, 'device': 'cpu'}, typed from Config."""
    types = {f.name: f.type for f in fields(Config)}
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in types:
            raise SystemExit(f"--set {pair!r}: expected FIELD=VALUE with FIELD one of {sorted(types)}")
        if types[key] is bool:
            # bool("false") is True in Python (any non-empty string), so parse words explicitly
            word = value.strip().lower()
            if word not in _TRUE | _FALSE:
                raise SystemExit(f"--set {pair!r}: {key} must be true/false (or 1/0, yes/no, on/off)")
            out[key] = word in _TRUE
        else:
            out[key] = types[key](value)
    return out


# ---------------------------------------------------------------- inference for self-play / arena

def make_evaluate(net):
    """The evaluate function self-play and the arena pass to MCTS.

    net.eval() matters: BatchNorm in training mode during self-play is a silent bug.
    Batched self-play: predict_fast = same results as predict_batch, batch built in numpy.
    """
    from agents.Group004.inference import InferenceEngine
    net.eval()
    return InferenceEngine(net).predict_fast


# ---------------------------------------------------------------- saving and resuming

def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def save_round(trainer, buffer, cfg, rnd):
    """Checkpoint, buffer, then state.json last, each written to a temp file and renamed.

    If the job dies part-way, state.json still names the previous round, so a resume
    replays at most one round.
    """
    os.makedirs(cfg.run_dir, exist_ok=True)
    trainer.save_checkpoint(folder=cfg.run_dir, filename=CHECKPOINT + ".tmp")
    os.replace(os.path.join(cfg.run_dir, CHECKPOINT + ".tmp"), os.path.join(cfg.run_dir, CHECKPOINT))
    buffer.save(os.path.join(cfg.run_dir, BUFFER))
    _atomic_json({"round": rnd, "positions": len(buffer), "config": cfg.to_dict()},
                 os.path.join(cfg.run_dir, STATE))


def restore(trainer, buffer, cfg):
    """Load checkpoint and buffer from cfg.run_dir; return the round to start from."""
    state_path = os.path.join(cfg.run_dir, STATE)
    if not os.path.exists(state_path):
        log.warning("--resume: no %s in %s, starting from round 0", STATE, cfg.run_dir)
        return 0
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    trainer.load_checkpoint(folder=cfg.run_dir, filename=CHECKPOINT)  # raises if net shape differs
    buffer_path = os.path.join(cfg.run_dir, BUFFER)
    if os.path.exists(buffer_path):
        buffer.load(buffer_path)
    log.info("resumed after round %d with %d positions", state["round"], len(buffer))
    return state["round"] + 1


def log_csv(cfg, rnd, history):
    """Append one row per epoch to run_dir/log.csv (header written once)."""
    os.makedirs(cfg.run_dir, exist_ok=True)
    path = os.path.join(cfg.run_dir, LOG_CSV)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["round", "epoch", "p_loss", "v_loss", "secs"])
        if new:
            w.writeheader()
        for row in history:
            w.writerow({"round": rnd, **{k: row[k] for k in ("epoch", "p_loss", "v_loss", "secs")}})


# ---------------------------------------------------------------- best net

def export_best(net, cfg, path):
    """Slim file for the agent: CPU tensors, no optimizer."""
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    tmp = path + ".tmp"
    torch.save({"net": state, "config": cfg.net_config()}, tmp)
    os.replace(tmp, path)


def load_best(cfg, path):
    ckpt = torch.load(path, map_location="cpu")
    if ckpt["config"] != cfg.net_config():
        raise ValueError(f"{path} is {ckpt['config']}, this run is {cfg.net_config()}")
    net = HexNet(**ckpt["config"])
    net.load_state_dict(ckpt["net"])
    return net.to(cfg.torch_device())


def maybe_promote(trainer, cfg, rnd):
    """Play the new net against best.pt; replace best.pt if the new net wins enough.

    Assumes arena.py will provide play_match(evaluate_new, evaluate_best, cfg) -> share of
    games won by the first net (colours alternated inside). Returns True if promoted.
    """
    best_path = os.path.join(cfg.run_dir, BEST)
    os.makedirs(cfg.run_dir, exist_ok=True)
    if not os.path.exists(best_path):
        export_best(trainer.net, cfg, best_path)
        log.info("round %d: no best net yet, saved the current one", rnd)
        return True
    best_net = load_best(cfg, best_path)
    score = play_match(make_evaluate(trainer.net), make_evaluate(best_net), cfg)
    promoted = score >= cfg.promote_threshold
    if promoted:
        export_best(trainer.net, cfg, best_path)
    log.info("round %d: new net scored %.1f%% vs best -> %s", rnd, 100 * score,
             "promoted" if promoted else "kept old best")
    return promoted


def main(cfg, resume=False):
    """Run cfg.rounds rounds of: self-play with the current net -> add to the buffer ->
    train on a sample -> save. Every eval_every rounds, export best.pt and a numbered copy.
    """
    # Parallel self-play: the main process only trains (workers do self-play), so it gets
    # every core. (Previously cores // workers, which left training 1 thread with 32 workers.)
    torch.set_num_threads(cpu_threads())
    trainer = Trainer(**cfg.net_config(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=cfg.torch_device())
    buffer = ReplayBuffer(cfg.buffer_positions, n=cfg.size)
    start = restore(trainer, buffer, cfg) if resume else 0

    # Parallel self-play: one pool for the whole run, so workers import torch once.
    # "spawn" starts clean processes (torch and fork don't mix well; also works on Windows).
    workers = cfg.selfplay_procs()
    pool = None
    if workers > 1:
        # batched self-play: each worker's net goes on cfg.selfplay_device (cpu or cuda)
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                            initargs=(cfg.net_config(), cfg.selfplay_device))
        log.info("self-play: %d worker processes, 1 torch thread each, nets on %s, "
                 "up to %d open games per worker, fast net %s", workers, cfg.selfplay_device,
                 cfg.concurrent_games, "on" if cfg.selfplay_fast_net else "off")
    try:
        for rnd in range(start, cfg.rounds):
            train_one_round(trainer, buffer, cfg, rnd, pool, workers)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def train_one_round(trainer, buffer, cfg, rnd, pool, workers):
    """One round: self-play, train, save.
    (Split out of main() so main's parallel self-play pool can sit in a try/finally.)
    """
    # a different seed each round, or every round replays the same random choices
    t0 = time.perf_counter()
    if pool is not None:   # parallel self-play
        games = run_selfplay_parallel(pool, trainer.net, cfg, cfg.games_per_round,
                                      seed=cfg.seed + rnd, workers=workers)
    else:
        games = run_selfplay(make_evaluate(trainer.net), cfg, cfg.games_per_round, seed=cfg.seed + rnd)
    secs = time.perf_counter() - t0
    # Parallel self-play: games/min is the number to watch on the HPC
    log.info("round %d self-play: %d games, %d positions in %.0fs (%.1f games/min)",
             rnd, cfg.games_per_round, len(games), secs, 60 * cfg.games_per_round / max(secs, 1e-9))
    buffer.add(games)
    if len(buffer) >= cfg.min_buffer:
        # Per-round sampling: train on train_reuse x (positions added this round), drawn at
        # random from the whole buffer, so the cost doesn't grow as the buffer fills.
        # Seeded by (seed, round) so a resumed run draws the same sample.
        sample_rng = np.random.default_rng([cfg.seed, rnd])
        k = cfg.train_reuse * len(games)
        history = trainer.train(*buffer.sample(k, sample_rng), epochs=cfg.epochs,
                                batch_size=cfg.batch_size, log=log.info)
        log_csv(cfg, rnd, history)
    save_round(trainer, buffer, cfg, rnd)
    if (rnd + 1) % cfg.eval_every == 0:
        export_best(trainer.net, cfg, os.path.join(cfg.run_dir, BEST))
        export_best(trainer.net, cfg, os.path.join(cfg.run_dir, f"net_{rnd:04d}.pt"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()
    main(get_config(args.config, **args.overrides), args.resume)
