from dataclasses import dataclass, replace, asdict
from pathlib import Path
import json


@dataclass(frozen=True)
class HexConfig(object):
    name: str
    seed: int = 0

    # board and network
    size: int = 11
    channels: int = 64
    blocks: int = 6
    head: str = "fc"  # "fc" (original heads) or "conv" (convolutional policy head, pooled value head)

    # MCTS
    num_simulations: int = 800  # per move in self-play
    c_puct: float = 1.25
    dirichlet_alpha: float = 0.1  # roughly 10 / number of legal moves
    dirichlet_frac: float = 0.25  # how much noise is mixed into the root priors
    temp_moves: int = 12  # sample moves for this many plies, then play the best

    # self-play and buffer
    rounds: int = 300
    games_per_round: int = 128
    games_in_parallel: int = 64
    buffer_positions: int = 500_000  # buffer capacity
    min_buffer: int = 20_000  # don't train until this many positions

    # training
    batch_size: int = 256
    train_steps: int = 235
    lr: float = 1e-4    # NOTE: it was 1e-3 for the first 832 rounds, kicking it down since literature does this
    weight_decay: float = 1e-4

    # evaluation
    eval_every: int = 10  # rounds between arena checks
    promote_threshold: float = 0.55
    arena_games: int = 50

    # multithreading
    num_workers: int = 10

    full_sims: int = 600  # playout cap randomisation: sims on a "full" (stored) move
    fast_sims: int = 100  # sims on a "fast" (not stored) move
    full_prob: float = 0.25  # fraction of moves that get a full search
    random_open_prob: float = 0.5

    cpp_selfplay: bool = False  # use the C++ search in self-play (needs hexmcts built)
    leaves_per_game: int = 1

    @property
    def run_dir(self) -> Path:
        return Path("runs") / self.name

    def save(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.json").write_text(json.dumps(asdict(self), indent=2))

BASE = HexConfig(name="11x11_main")

CONFIGS = {
    "5x5_debug": replace(BASE, name="5x5_debug", size=5, channels=32, blocks=4,
                         num_simulations=50, dirichlet_alpha=0.5, temp_moves=4,
                         rounds=30, games_per_round=64, games_in_parallel=16,
                         buffer_positions=20_000, min_buffer=1_000,
                         train_steps=50, eval_every=5, arena_games=50, full_sims=100, fast_sims=25),
    "7x7": replace(BASE, name="7x7", size=7, num_simulations=100, dirichlet_alpha=0.2,
                   temp_moves=8, rounds=200, games_in_parallel=32, buffer_positions=100_000,
                   min_buffer=5_000),
    "11x11_main": BASE,

    "11x11_exp": replace(BASE, name="11x11_exp", games_per_round=256, games_in_parallel=64, fast_sims=64, lr=3e-4, blocks=10, train_steps=120, cpp_selfplay=True, leaves_per_game=4),
    # 8 blocks x 96 channels with the "conv" heads; first trained on KataHex labels by kata_student.py --head conv
    "8x96c": replace(BASE, name="8x96c", channels=96, blocks=8, head="conv", games_per_round=640, games_in_parallel=128,
                     num_workers=5, full_sims=600, fast_sims=150, lr=3e-5, train_steps=600, random_open_prob=0.1,
                     temp_moves=8, cpp_selfplay=True, leaves_per_game=4),
}