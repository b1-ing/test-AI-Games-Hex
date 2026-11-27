import numpy as np
import torch
from src.Colour import Colour
from agents.Group004.game_state import Hex
from agents.Group004.inference import InferenceEngine, board_array, colour_id
from agents.Group004.mcts import (PNode, advance, backup, expand_and_backup, expand_root,
                                  root_visits, search, select_leaf, set_root_priors)
from agents.Group004.net import HexNet
from agents.Group004.training.fastnet import fast_selfplay_net   # batched self-play

def visits_to_pi(visits, player, n):
    pi = np.zeros((n, n), np.float32)
    for (x, y), count in visits.items():
        pi[x, y] = count
    if player == Colour.BLUE:
        pi = pi.T                                  # same frame as encode()
    return (pi / pi.sum()).reshape(-1)

def rotate180(board, pi, n):
    return board[::-1, ::-1].copy(), pi.reshape(n, n)[::-1, ::-1].reshape(-1).copy()


# ---------------------------------------------------------------- per-move / per-game helpers
# Shared by the one-game-at-a-time loop (play_one_game) and the batched driver
# (play_games_batched), so both record positions and choose moves identically.

def _record_and_choose(game, visits, history, cfg, rng):
    """Record the position + search policy, then pick the move (sampled early, best later)."""
    player = game.current_player
    # the buffer stores ints: board 0/1/2, player 1/2
    history.append((board_array(game.board), colour_id(player),
                    visits_to_pi(visits, player, cfg.size)))
    moves, counts = zip(*visits.items())
    if len(history) <= cfg.temp_moves:         # explore early
        return moves[rng.choice(len(moves), p=np.array(counts) / sum(counts))]
    return moves[int(np.argmax(counts))]       # then play the best move


def _game_positions(history, winner, n):
    """Finished game -> training positions (board, player, pi, z), each also rotated 180°."""
    out = []
    for board, player, pi in history:
        z = 1 if player == colour_id(winner) else -1   # player is stored as 1/2
        out.append((board, player, pi, z))
        rb, rpi = rotate180(board, pi, n)
        out.append((rb, player, rpi, z))           # 180° rotation keeps who connects where
    return out


def play_one_game(evaluate, cfg, rng):
    game, root, history = Hex(cfg.size), None, []
    while game.winner is None:
        visits, root = search(game, evaluate, sims=cfg.sims, noise=True, root=root,
                              c_puct=cfg.c_puct, dirichlet_alpha=cfg.dirichlet_alpha,
                              dirichlet_eps=cfg.dirichlet_eps, rng=rng)
        move = _record_and_choose(game, visits, history, cfg, rng)
        game.make_move(move)
        root = advance(root, move)
    return _game_positions(history, game.winner, cfg.size)


# ---------------------------------------------------------------- Batched self-play (GPU)
#
# One net call per simulation (batch size 1) leaves a GPU almost idle. Here up to
# cfg.concurrent_games games are open at once and search in lockstep:
#
#   for each move:
#     - expand any unexpanded roots          (one batched net call)
#     - fresh Dirichlet noise on every root
#     - repeat cfg.sims times:
#         every game walks its own tree to a leaf          (select_leaf, CPU)
#         terminal leaves back up the real result at once  (no net call)
#         ALL other leaves -> ONE net call                  (GPU)
#         every game expands its leaf and backs up          (expand_and_backup)
#     - every game records its position and plays its move (same helper as play_one_game)
#     - finished games are emitted; new games start until `games` have been played
#
# Each game's tree only ever sees its own leaves, in the same order as search() would
# visit them, so with one open game this produces exactly what play_one_game does
# (tests/test_training.py::test_batched_selfplay_matches_serial_with_one_game).

class _Slot:
    """Batched self-play: one open game, its search tree and its recorded history."""
    __slots__ = ("game", "root", "history")

    def __init__(self, size):
        self.game, self.root, self.history = Hex(size), None, []


def play_games_batched(evaluate, cfg, games, rng, concurrent=None):
    """Batched self-play: play `games` games, `concurrent` at a time, batching every net call.

    Returns positions in the same format as play_one_game (games in order of finishing).
    """
    concurrent = min(concurrent or cfg.concurrent_games, games)
    out, started = [], 0
    slots = []
    while started < games and len(slots) < concurrent:
        slots.append(_Slot(cfg.size))
        started += 1

    while slots:
        # roots that have no children yet (new games, or a move the search never expanded)
        fresh = [s for s in slots if s.root is None or not s.root.expanded]
        for s in fresh:
            if s.root is None:
                s.root = PNode(1.0)
        if fresh:
            policies, _ = evaluate([s.game for s in fresh])
            for s, p in zip(fresh, policies):
                expand_root(s.root, s.game, p)
        for s in slots:
            set_root_priors(s.root, True, rng, cfg.dirichlet_alpha, cfg.dirichlet_eps)

        for _ in range(cfg.sims):
            pending = []                                   # (state, path) needing the net
            for s in slots:
                state, path = select_leaf(s.root, s.game, cfg.c_puct)
                if state.winner is not None:
                    backup(path, 1.0)                      # the player who just moved has won
                else:
                    pending.append((state, path))
            if pending:
                policies, values = evaluate([state for state, _ in pending])   # ONE call
                for (state, path), p, v in zip(pending, policies, values):
                    expand_and_backup(path, state, p, v)

        still_open = []
        for s in slots:
            move = _record_and_choose(s.game, root_visits(s.root), s.history, cfg, rng)
            s.game.make_move(move)
            s.root = advance(s.root, move)
            if s.game.winner is None:
                still_open.append(s)
            else:
                out += _game_positions(s.history, s.game.winner, cfg.size)
                if started < games:                        # keep the batch full
                    still_open.append(_Slot(cfg.size))
                    started += 1
        slots = still_open
    return out


def run_selfplay(evaluate, cfg, games, seed=0):
    """Play `games` games in this process (used for 1 worker, and inside each worker of the
    parallel path). `seed` may be an int or a numpy SeedSequence.
    Batched self-play: with cfg.concurrent_games > 1 the games search in lockstep and share
    net calls (play_games_batched); otherwise one game at a time (play_one_game)."""
    rng = np.random.default_rng(seed)
    if cfg.concurrent_games > 1:
        return play_games_batched(evaluate, cfg, games, rng)
    data = []
    for _ in range(games):
        data += play_one_game(evaluate, cfg, rng)
    return data


# ---------------------------------------------------------------- Parallel self-play
#
# Games are independent, so a round's games are split across worker processes, one per
# core. coach.py creates the pool once (spawn context) and calls run_selfplay_parallel
# each round with the current net. Each worker:
#   - is started once with _init_worker: 1 torch thread, its own copy of the net on
#     cfg.selfplay_device (N workers x 1 thread each, not N workers fighting over N threads)
#   - each round, loads the new weights (~2 MB) and plays its share of the games with
#     run_selfplay above (batched if cfg.concurrent_games > 1)
# Batched self-play (GPU): with selfplay_device="cuda", every worker puts its net on the
# GPU and they all share it; each worker's tree search runs on its own CPU core.

_WORKER_NET = None      # Parallel self-play: this worker's HexNet on its device, set by _init_worker
_WORKER_DEVICE = "cpu"  # Batched self-play: "cpu" or "cuda"


def _init_worker(net_config, device="cpu"):
    """Parallel self-play: runs once in each worker process when the pool starts."""
    global _WORKER_NET, _WORKER_DEVICE
    torch.set_num_threads(1)
    _WORKER_NET = HexNet(**net_config).to(device).eval()   # batched self-play: device may be cuda
    _WORKER_DEVICE = device


def _play_chunk(weights, cfg, games, seed_seq):
    """Parallel self-play: one task = load this round's weights, play `games` games."""
    _WORKER_NET.load_state_dict(weights)
    net = _WORKER_NET
    # Fast self-play net switch: if on, play with a copy that has BatchNorm folded in (and
    # CUDA graphs on GPU, see fastnet.py), rebuilt for this round's weights. Same outputs.
    if cfg.selfplay_fast_net:
        net = fast_selfplay_net(_WORKER_NET, _WORKER_DEVICE)
    # predict_fast gives the same results as predict_batch, with the batch built in numpy
    return run_selfplay(InferenceEngine(net).predict_fast, cfg, games, seed=seed_seq)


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
