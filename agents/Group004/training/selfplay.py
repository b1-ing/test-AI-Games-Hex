import numpy as np
import torch
from src.Colour import Colour
from agents.Group004.game_state import Hex
from agents.Group004.inference import InferenceEngine, board_array, colour_id
from agents.Group004.mcts import search, advance
from agents.Group004.net import HexNet

def visits_to_pi(visits, player, n):
    pi = np.zeros((n, n), np.float32)
    for (x, y), count in visits.items():
        pi[x, y] = count
    if player == Colour.BLUE:
        pi = pi.T                                  # same frame as encode()
    return (pi / pi.sum()).reshape(-1)

def rotate180(board, pi, n):
    return board[::-1, ::-1].copy(), pi.reshape(n, n)[::-1, ::-1].reshape(-1).copy()

def play_one_game(evaluate, cfg, rng):
    game, root, history = Hex(cfg.size), None, []
    while game.winner is None:
        visits, root = search(game, evaluate, sims=cfg.sims, noise=True, root=root,
                              c_puct=cfg.c_puct, dirichlet_alpha=cfg.dirichlet_alpha,
                              dirichlet_eps=cfg.dirichlet_eps, rng=rng)
        player = game.current_player
        # the buffer stores ints: board 0/1/2, player 1/2
        history.append((board_array(game.board), colour_id(player),
                        visits_to_pi(visits, player, cfg.size)))
        moves, counts = zip(*visits.items())
        if len(history) <= cfg.temp_moves:         # explore early
            move = moves[rng.choice(len(moves), p=np.array(counts) / sum(counts))]
        else:                                      # then play the best move
            move = moves[int(np.argmax(counts))]
        game.make_move(move)
        root = advance(root, move)

    out = []
    for board, player, pi in history:
        z = 1 if player == colour_id(game.winner) else -1   # player is stored as 1/2
        out.append((board, player, pi, z))
        rb, rpi = rotate180(board, pi, cfg.size)
        out.append((rb, player, rpi, z))           # 180° rotation keeps who connects where
    return out

def run_selfplay(evaluate, cfg, games, seed=0):
    """Play `games` games one after another in this process (used for 1 worker, and inside
    each worker of the parallel path). `seed` may be an int or a numpy SeedSequence."""
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(games):
        data += play_one_game(evaluate, cfg, rng)
    return data


# ---------------------------------------------------------------- Parallel self-play
#
# Games are independent, so a round's games are split across worker processes, one per
# core. coach.py creates the pool once (spawn context) and calls run_selfplay_parallel
# each round with the current net. Each worker:
#   - is started once with _init_worker: 1 torch thread, its own CPU copy of the net
#     (N workers x 1 thread each, rather than N workers fighting over N threads each)
#   - each round, loads the new weights (~2 MB) and plays its share of the games with
#     the unchanged single-process code above
# Workers always run on CPU, even if training uses a GPU.

_WORKER_NET = None   # Parallel self-play: this worker process's net, set by _init_worker


def _init_worker(net_config):
    """Parallel self-play: runs once in each worker process when the pool starts."""
    global _WORKER_NET
    torch.set_num_threads(1)
    _WORKER_NET = HexNet(**net_config).eval()


def _play_chunk(weights, cfg, games, seed_seq):
    """Parallel self-play: one task = load this round's weights, play `games` games."""
    _WORKER_NET.load_state_dict(weights)
    return run_selfplay(InferenceEngine(_WORKER_NET).predict_batch, cfg, games, seed=seed_seq)


def split_games(games, workers):
    """Parallel self-play: share `games` as evenly as possible, e.g. 10 over 4 -> [3, 3, 2, 2]."""
    base, extra = divmod(games, workers)
    return [base + (i < extra) for i in range(workers) if base + (i < extra) > 0]


def run_selfplay_parallel(pool, net, cfg, games, seed, workers):
    """Parallel self-play: same output as run_selfplay, games spread over the pool's workers.

    Each chunk gets its own independent random stream (SeedSequence.spawn), so the run is
    reproducible for a given seed and worker count, and no two workers repeat each other.
    """
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    chunks = split_games(games, workers)
    seeds = np.random.SeedSequence(seed).spawn(len(chunks))
    results = pool.starmap(_play_chunk, [(weights, cfg, g, s) for g, s in zip(chunks, seeds)])
    return [position for chunk in results for position in chunk]