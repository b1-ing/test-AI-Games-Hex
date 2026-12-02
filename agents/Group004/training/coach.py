from pathlib import Path
import argparse, csv, json, os, time
import logging, os, argparse
import numpy as np
import multiprocessing as mp
from agents.Group004.training.trainer import Trainer
from agents.Group004.training.buffer import ReplayBuffer
from agents.Group004.training.selfplay import run_selfplay_batched, _worker_init, run_selfplay_parallel
from agents.Group004.training.config import CONFIGS
from dataclasses import replace
log = logging.getLogger(__name__)


AGENT_WEIGHTS = Path("agents/Group004/weights/best.pt")

def log_csv(path, row):
    path = Path(path)
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)

def save_round(trainer, buffer, cfg, rnd, rng):
    run_dir = cfg.run_dir
    trainer.save_checkpoint(run_dir, f"round_{rnd:04d}.pt")
    buffer.save(str(run_dir / "buffer.npz"))
    write_json_atomic(run_dir / "state.json", {
        "round": rnd,  # last COMPLETED round
        "rng": rng.bit_generator.state,  # optional: exact repeatability
    })

def write_json_atomic(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)

def restore(trainer, buffer, cfg, rng):
    state_path = cfg.run_dir / "state.json"
    if not state_path.exists():
        return 0                                         # fresh run: start at round 0
    state = json.loads(state_path.read_text())
    rnd = state["round"]
    trainer.load_checkpoint(cfg.run_dir, f"round_{rnd:04d}.pt")
    buffer.load(str(cfg.run_dir / "buffer.npz"))
    if "rng" in state:
        rng.bit_generator.state = state["rng"]
    return rnd + 1

def maybe_promote(trainer, cfg, rnd):
    """For now: always promote (no arena gate). Replace with an arena check once arena.py exists."""
    target = AGENT_WEIGHTS if cfg.size == 11 else cfg.run_dir / "best_weights.pt"
    trainer.export_weights(str(target))
    trainer.save_checkpoint(cfg.run_dir, "best.pt")
    print(f"round {rnd}: promoted latest net to {target}", flush=True)


def main(cfg, resume=False):
    """
    Performs numIters iterations with numEps episodes of self-play in each
    iteration. After every iteration, it retrains neural network with
    examples in trainExamples (which has a maximum length of maxlenofQueue).
    It then pits the new neural network against the old one and accepts it
    only if it wins >= updateThreshold fraction of games.
    """
    cfg.save()
    trainer = Trainer(n=cfg.size, channels=cfg.channels, blocks=cfg.blocks, lr=cfg.lr, weight_decay=cfg.weight_decay) #net is initialised here
    buffer = ReplayBuffer(n=cfg.size, capacity=cfg.buffer_positions)
    rng = np.random.default_rng(cfg.seed)
    start = restore(trainer, buffer, cfg, rng) if resume else 0
    for g in trainer.opt.param_groups:
        g["lr"] = cfg.lr

    pool = mp.get_context("spawn").Pool(cfg.num_workers, initializer=_worker_init)
    try:
        for rnd in range(start, cfg.rounds):
            t0 = time.perf_counter()
            positions = run_selfplay_parallel(cfg, trainer, pool, cfg.num_workers, rnd)  # selfplay.py
            buffer.add(positions)
            selfplay_secs = time.perf_counter() - t0
            stats = {"p_loss": "", "v_loss": "", "secs": 0.0}
            if len(buffer) >= cfg.min_buffer:
                stats = trainer.train(buffer, cfg.train_steps, cfg.batch_size, rng)

            log_csv(cfg.run_dir / "train_log.csv", {
                "round": rnd, "games": (rnd + 1) * cfg.games_per_round,
                "positions": len(positions), "buffer": len(buffer),
                "p_loss": stats["p_loss"], "v_loss": stats["v_loss"],
                "selfplay_secs": round(selfplay_secs, 1), "train_secs": round(stats["secs"], 1)})
            save_round(trainer, buffer, cfg, rnd, rng)
            if (rnd+1) % cfg.eval_every == 0:
                maybe_promote(trainer, cfg, rnd)
    finally:
        pool.close()
        pool.join()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="5x5_debug", choices=CONFIGS)
    p.add_argument("--rounds", type=int, help="override the config's number of rounds")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()                                  # --config, --resume
    cfg = CONFIGS[args.config]
    if args.rounds is not None:
        cfg = replace(cfg, rounds=args.rounds)
    main(cfg, args.resume)
