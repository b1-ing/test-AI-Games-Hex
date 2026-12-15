import sys

from agents.Group004.inference import board_array, colour_id, predict_arrays

try:
    from agents.Group004 import hexmcts
except ImportError as e:
    hexmcts = None
    print(f"[mcts_fast] C++ module not available, using Python MCTS: {e}", file=sys.stderr)


def advance_tree(root, action):
    if root is None or action is None:
        return None
    if hexmcts is not None and isinstance(root, hexmcts.MCTS):
        return root if root.advance(*action) else None
    return root.children.get(action)


def run_mcts_batched(cfg, game, nnet, batch_size=16, root=None):
    if hexmcts is None:
        from agents.Group004.mcts_new import run_mcts_batched as python_version
        return python_version(cfg, game, nnet, batch_size, root=root)

    tree = root
    if tree is None:
        tree = hexmcts.MCTS()
        tree.reset(board_array(game.board), colour_id(game.current_player))

    while tree.simulations_done < cfg.num_simulations:           # while done < num_simulations
        boards, players = tree.select_leaves(batch_size, cfg.num_simulations)
        if len(boards) == 0:                                     # if not leaves: continue
            continue

        policies, values = predict_arrays(boards, players, nnet)  # predict_batch(games, nnet)

        tree.backup(policies, values)                            # expand + backpropagate

    action = tree.best_action()                                  # select_action(training=False)

    return action, tree