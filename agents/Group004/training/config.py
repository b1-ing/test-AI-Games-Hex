"""Training settings, one named Config per experiment.

Usage:
    from agents.Group004.training.config import get_config
    cfg = get_config("smoke5")                 # a preset
    cfg = get_config("full11", sims=400)       # a preset with overrides

    python -m agents.Group004.training.config  # print every preset

Field names match what coach.py and selfplay.py read (cfg.size, cfg.sims, ...).
Nothing here runs on import.
"""
import os
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Config:
    name: str

    # board and network (these three are what Trainer.config / best.pt store)
    size: int = 11
    channels: int = 64
    blocks: int = 6

    # hardware
    device: str = "auto"            # "auto" (cuda if available), "cuda" or "cpu"
    # Parallel self-play: number of worker processes, 1 torch thread each.
    # 0 = auto: one per CPU this job may use (on Slurm: the cores you were allocated).
    # 1 = no pool, games played in the main process (local runs, tests).
    selfplay_workers: int = 1
    # Batched self-play (GPU): where each self-play worker's net runs ("cpu" or "cuda"), and
    # how many games each worker keeps open at once, sharing every net call.
    # concurrent_games=1 is the original one-game-at-a-time search (batch size 1 per call).
    selfplay_device: str = "cpu"
    concurrent_games: int = 1
    # Fast self-play net switch (training/fastnet.py): when true, each worker plays with a
    # copy of the net that has BatchNorm folded in, plus CUDA graphs on the GPU. Same outputs,
    # much faster on GPU (~2.5x measured); off by default so a first run uses the plain net.
    # Turn on with:  --set selfplay_fast_net=true   (works on --resume too)
    selfplay_fast_net: bool = False

    # self-play
    games_per_round: int = 100
    sims: int = 200                 # MCTS simulations per move
    temp_moves: int = 12            # sample from pi for this many moves, then play the most-visited
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.1    # roughly 10 / number of legal moves at the start
    dirichlet_eps: float = 0.25     # share of the root prior replaced by noise

    # replay buffer
    buffer_positions: int = 500_000
    min_buffer: int = 20_000        # don't train until the buffer holds this many positions

    # optimisation
    # Per-round sampling: each round trains on train_reuse x (new positions) randomly sampled
    # from the buffer, `epochs` passes over that sample. Each position is then trained on
    # about train_reuse x epochs times while it is in the buffer.
    train_reuse: int = 6
    epochs: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # loop, evaluation and output
    rounds: int = 300
    eval_every: int = 5             # run the arena every N rounds
    arena_games: int = 40           # even, so both nets play both colours equally
    promote_threshold: float = 0.55 # new net becomes best if it wins at least this share
    seed: int = 0
    out_dir: str = ""               # empty means runs/<name>, relative to the repo root

    def __post_init__(self):
        cells = self.size * self.size
        checks = [
            (self.size >= 3, "size must be at least 3"),
            (self.channels > 0 and self.blocks > 0, "channels and blocks must be positive"),
            (self.device in ("auto", "cuda", "cpu"), "device must be 'auto', 'cuda' or 'cpu'"),
            (self.selfplay_workers >= 0, "selfplay_workers must be 0 (auto) or more"),  # parallel self-play
            (self.selfplay_device in ("cpu", "cuda"), "selfplay_device must be 'cpu' or 'cuda'"),  # batched
            (self.concurrent_games >= 1, "concurrent_games must be at least 1"),              # batched
            (self.sims >= 2, "sims must be at least 2"),
            (0 <= self.temp_moves <= cells, f"temp_moves must be between 0 and {cells}"),
            (self.dirichlet_alpha > 0, "dirichlet_alpha must be positive"),
            (0 <= self.dirichlet_eps <= 1, "dirichlet_eps must be between 0 and 1"),
            (0 < self.min_buffer <= self.buffer_positions, "min_buffer must be in 1..buffer_positions"),
            (self.batch_size > 0 and self.epochs > 0, "batch_size and epochs must be positive"),
            (self.train_reuse > 0, "train_reuse must be positive"),   # per-round sampling
            (self.rounds > 0 and self.eval_every > 0, "rounds and eval_every must be positive"),
            (self.arena_games > 0 and self.arena_games % 2 == 0, "arena_games must be a positive even number"),
            (0.5 <= self.promote_threshold < 1, "promote_threshold must be in [0.5, 1)"),
        ]
        problems = [msg for ok, msg in checks if not ok]
        if problems:
            raise ValueError(f"Config {self.name!r}: " + "; ".join(problems))

    @property
    def run_dir(self):
        return self.out_dir or os.path.join("runs", self.name)

    def torch_device(self):
        """The device string to pass to Trainer / .to(): resolves "auto"."""
        if self.device != "auto":
            return self.device
        import torch  # imported here so reading a config doesn't need torch
        return "cuda" if torch.cuda.is_available() else "cpu"

    def selfplay_procs(self):
        """Parallel self-play: how many worker processes to run (resolves 0 = auto)."""
        return self.selfplay_workers or cpu_threads()

    def net_config(self):
        """The dict Trainer stores as self.config and best.pt stores as "config"."""
        return {"n": self.size, "channels": self.channels, "blocks": self.blocks}

    def to_dict(self):
        """Plain dict, for saving next to checkpoints and in the CSV log."""
        return asdict(self)


CONFIGS = {
    # 5x5 smoke test: the whole loop in under 10 minutes on a laptop CPU.
    # Shows whether encode, the value sign and the targets are wired correctly.
    "smoke5": Config(
        name="smoke5", size=5, channels=32, blocks=2, device="cpu",
        games_per_round=20, sims=50, temp_moves=4, dirichlet_alpha=0.4,
        buffer_positions=20_000, min_buffer=500,
        batch_size=128,   # per-round sampling: epochs / train_reuse use the defaults (1, 6)
        rounds=15, eval_every=5, arena_games=20,
    ),
    # 7x7: a longer local run to check that the net actually gets stronger.
    "mid7": Config(
        name="mid7", size=7, channels=48, blocks=4,
        games_per_round=50, sims=100, temp_moves=8, dirichlet_alpha=0.2,
        buffer_positions=100_000, min_buffer=5_000,
        rounds=60, eval_every=5, arena_games=30,
        selfplay_workers=0,   # parallel self-play: one worker per core
    ),
    # 11x11 on the HPC. Net size matches net.py's defaults (64 channels, 6 blocks).
    # Parallel self-play: selfplay_workers=0 uses every core the job was given.
    "full11": Config(name="full11", selfplay_workers=0),
    # Batched self-play (GPU): same net and game settings as full11, for a GPU node with a few
    # CPU cores (e.g. 1 x L40S + 8 cores). One worker per core, all sharing the GPU; each
    # worker keeps its share of the round's games open at once, so every net call is a batch.
    # concurrent_games is an upper limit per worker: 128 games over 8 workers = 16 each, so
    # each worker keeps all 16 open = batches of up to 16 per call (fewer as games finish).
    "full11_gpu": Config(name="full11_gpu", device="cuda", selfplay_workers=0,
                         selfplay_device="cuda", concurrent_games=64, games_per_round=128),
}


def get_config(name, **overrides):
    """Return preset `name`, with any fields replaced by `overrides`."""
    if name not in CONFIGS:
        raise KeyError(f"Unknown config {name!r}; choose from {sorted(CONFIGS)}")
    known = {f.name for f in fields(Config)}
    unknown = set(overrides) - known
    if unknown:
        raise KeyError(f"Unknown config fields {sorted(unknown)}")
    return replace(CONFIGS[name], **overrides)


def cpu_threads():
    """CPUs this process may use (respects HPC/Docker CPU limits on Linux)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # Windows and macOS have no sched_getaffinity
        return os.cpu_count() or 1


if __name__ == "__main__":
    names = list(CONFIGS)
    print(f"{'field':<18}" + "".join(f"{n:>12}" for n in names))
    for f in fields(Config):
        if f.name == "name":
            continue
        print(f"{f.name:<18}" + "".join(f"{str(getattr(CONFIGS[n], f.name)):>12}" for n in names))
