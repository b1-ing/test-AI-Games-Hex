import numpy as np
import random, torch

from agents.Group004.game_state import Hex, RED, BLUE

from agents.Group004.net import HexNet
from agents.Group004.inference import board_array, colour_id, predict_batch
from agents.Group004.mcts_new import run_mcts, select_action, add_exploration_noise, backpropagate, Node, select_leaf, expand



def _worker_init():
    # sets up a thread
    torch.set_num_threads(1)

def play_chunk(args):
    state_dict, net_config, cfg, games, seed, device = args
    random.seed(seed)
    np.random.seed(seed)  # different seed per worker
    torch.manual_seed(seed)
    net = HexNet(**net_config)
    net.load_state_dict(state_dict)
    net.to(device).eval()
    return run_selfplay_batched(cfg, net, games, cfg.games_in_parallel)

def run_selfplay_parallel(cfg, trainer, pool, num_workers, rnd):
    state = {k: v.detach().cpu() for k, v in trainer.net.state_dict().items()}
    base, extra = divmod(cfg.games_per_round, num_workers)
    shares = [base + (1 if i < extra else 0) for i in range(num_workers)]
    jobs = [(state, trainer.config, cfg, g, cfg.seed * 100_000 + rnd * 100 + i, trainer.device)
            for i, g in enumerate(shares) if g > 0] #sharding jobs to each worker
    results = pool.map(play_chunk, jobs)                 # waits for every worker
    return [pos for chunk in results for pos in chunk]


def run_selfplay(cfg, nnet, games):
    positions = []
    for _ in range(games):  # OUTER: how many games to play, e.g. 128 per round
        positions += play_one_game(cfg, nnet) #positions is a flat list of tuples (boards, players, pi, outcome z)
    return positions

def run_selfplay_batched(cfg, nnet, games, parallel):
    results = []
    active = []
    started = 0
    while active or started < games:
        while len(active) < parallel and started < games:
            game = Hex(cfg.size)
            active.append({"game": game, "history": [], "root": Node(0), "sims": 0})
            started += 1

        pending = []
        for slot in active:
            leaf = select_leaf(slot["root"], slot["game"])
            if leaf is None:
                slot["sims"] += 1
            else:
                path, scratch = leaf
                pending.append((slot, path, scratch))

        if pending:
            policies, values = predict_batch([scratch for _,_,scratch in pending], nnet)
            for (slot, path, scratch), policies, values in zip(pending, policies, values):
                leaf = path[-1]
                expand(leaf, scratch, policies)
                if leaf is slot["root"]:
                    add_exploration_noise(slot["root"], cfg.dirichlet_alpha, cfg.dirichlet_frac)
                else:
                    slot["sims"] += 1
                backpropagate(path, -values)


        for slot in list(active):
            game, sims = slot["game"], slot["sims"]
            root = slot.get("root")
            if sims < cfg.num_simulations:
                continue
            player = game.current_player
            slot["history"].append((board_array(game.board), colour_id(player), store_search_statistics(root, player, cfg.size)))
            action = select_action(game, root, training=True, temp_moves=cfg.temp_moves)
            game.make_move(action)

            if game.winner is None:
                child = root.children[action]  # subtree for the new position
                slot["root"] = child  # instead of Node(0)
                slot["sims"] = child.visit_count  # still run a full new search
                if child.expanded():  # already has children: noise goes on now
                    add_exploration_noise(child, cfg.dirichlet_alpha, cfg.dirichlet_frac)
            else:
                for board, player, pi in slot["history"]:
                    if player == colour_id(game.winner):
                        z = 1
                    else:
                        z = -1
                    results.append((board, player, pi, z))
                    rb, rpi = rotate180(board, pi, cfg.size)
                    results.append((rb, player, rpi, z))
                active.remove(slot)
    return results

def play_one_game(cfg, nnet):
    game = Hex(cfg.size)
    history = [] # history stores a tuple of the board state, the current player, and the pi (search statistics). snapshots of current game state
    while game.winner is None:
        action, root = run_mcts(cfg, game, nnet, training=True) #returns a selected action, and the root node
        player = game.current_player
        history.append((board_array(game.board), colour_id(player),
                        store_search_statistics(root, player, cfg.size)))
        game.make_move(action)
    output = []
    for board, player, pi in history:
        if player == colour_id(game.winner):
            z = 1
        else:
            z = -1
        output.append((board, player, pi, z))
        rb, rpi = rotate180(board, pi, cfg.size)
        output.append((rb, player, rpi, z))
    return output


def store_search_statistics(root, player, n):
    sum_visits = sum(child.visit_count for child in root.children.values())
    pi = np.zeros((n, n), np.float32)
    for (x, y), child in root.children.items():
        pi[x,y] = child.visit_count / sum_visits
    if player == BLUE:
        pi = pi.T
    return pi.reshape(-1)


def rotate180(board, pi, n):
    """
    Data augmentation of the board.
    Rotating the board 180 degrees gives the NN free additional training data
    """
    rb = board[::-1, ::-1].copy()
    rpi = pi.reshape(n, n)[::-1, ::-1].reshape(-1).copy()
    return rb, rpi
