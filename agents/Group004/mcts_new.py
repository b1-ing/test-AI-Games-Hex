# implementing generalised mcts based on the alphazero pseudocode
# source: https://gist.github.com/erenon/cb42f6656e5e04e854e6f44a7ac54023

import random
import numpy as np

from math import log, sqrt
from agents.Group004.game_state import Hex
from agents.Group004.inference import predict_batch
from src.Colour import Colour

# hyperparameters, now lives in config.py
c_base = 19652
c_init = 1.25
NUM_SAMPLING_MOVES = 10
DIRICHLET_ALPHA = 0.1   # todo: tune
EXPLORATION_FRACTION = 0.25
NUM_SIMULATIONS = 800
VIRTUAL_LOSS = 1


def apply_virtual_loss(path, sign):
    for node in path:
        node.visit_count += sign * VIRTUAL_LOSS
        node.value_sum -= sign * VIRTUAL_LOSS


class Node:
    def __init__(self, prior):
        self.visit_count = 0
        self.to_play = -1
        self.prior = prior
        self.value_sum = 0
        self.children = {}

    def expanded(self):
        return len(self.children) > 0

    def value(self):
        if self.visit_count == 0:
            return 0
        return self.value_sum / self.visit_count


def ucb_score(parent: Node, child: Node):
    pb_c = log((parent.visit_count + c_base + 1) / c_base) + c_init
    pb_c *= sqrt(parent.visit_count) / (child.visit_count + 1)
    prior_score = pb_c * child.prior
    value_score = child.value()
    return prior_score + value_score


def select_action(game: Hex, root, training=False, temp_moves=NUM_SAMPLING_MOVES):
    actions = list(root.children.keys())
    visits = [child.visit_count for child in root.children.values()]

    if training and game.number_of_moves < temp_moves:
        return random.choices(actions, weights=visits)[0]

    return actions[visits.index(max(visits))]


def select_child(node: Node):
    action, child = max(
        node.children.items(),
        key=lambda item: ucb_score(node, item[1])
    )
    return action, child


def evaluate(node, game, nnet):
    # no softmax as predict_batch does this
    policies, values = predict_batch([game], nnet)

    expand(node, game, policies[0])
    return float(values[0])


def expand(node, game, policy):
    node.to_play = game.current_player

    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if game.board[r][c] is None:
                node.children[(r, c)] = Node(
                    policy[r * game.SIZE + c]
                )


def backpropagate(search_path, value):
    # value is represented differently to pseudocode
    # node stores value for player who moved into it,
    # not player about to play
    # however the research paper suggests -1 to 1 scale...
    # if we have poor search performance
    # (potentially underexploring nodes)
    # it is likely to do with c_init being initialised wrong
    # todo: verify this logic makes sense!
    # edited to make it independent of player/color

    for node in reversed(search_path):
        node.value_sum += value
        node.visit_count += 1
        value = -value


def add_exploration_noise(
    node: Node,
    alpha=DIRICHLET_ALPHA,
    frac=EXPLORATION_FRACTION
):
    # ONLY FOR SELF PLAY
    # adds random bias to neural prior for the root note
    # during exploration
    # could use epsilon-greedy but this can make player
    # make terrible moves at critical moments
    # biases policy evaluation mechanism
    # https://jonathan-laurent.github.io/AlphaZero.jl/stable/reference/mcts/

    children = node.children.values()
    noise = np.random.dirichlet(
        [alpha] * len(node.children)
    )

    for child, n in zip(children, noise):
        child.prior = child.prior * (1 - frac) + n * frac


def select_leaf(root, game):
    # the bit of puct mcts inside the simulation loop

    node = root
    scratch_game = game.clone()
    search_path = [node]

    while node.expanded():
        action, node = select_child(node)
        scratch_game.make_move(action)
        search_path.append(node)

    if scratch_game.winner is not None:
        backpropagate(search_path, 1)
        return None

    return search_path, scratch_game


def run_mcts(cfg, game, nnet, training=False):
    root = Node(0)
    evaluate(root, game, nnet)

    if training:
        add_exploration_noise(
            root,
            cfg.dirichlet_alpha,
            cfg.dirichlet_frac
        )

    for _ in range(cfg.num_simulations):
        node = root
        scratch_game = game.clone()
        search_path = [node]

        while node.expanded():
            action, node = select_child(node)
            scratch_game.make_move(action)
            search_path.append(node)

        if scratch_game.winner is not None:
            backpropagate(search_path, 1)
        else:
            value = evaluate(node, scratch_game, nnet)
            backpropagate(search_path, -value)

    temp_moves = cfg.temp_moves if training else 0

    action = select_action(
        game, root, training, temp_moves
    )

    return action, root


def run_mcts_batched(cfg, game, nnet, batch_size=16, root=None):
    if root is None:
        root = Node(0)
    if not root.expanded():
        evaluate(root, game, nnet)
    done = sum(child.visit_count for child in root.children.values())

    while done < cfg.num_simulations:
        paths, leaves, games = [], [], []
        seen = set()

        for _ in range(
            min(batch_size, cfg.num_simulations - done)
        ):
            node = root
            scratch_game = game.clone()
            search_path = [node]

            while node.expanded():
                action, node = select_child(node)
                scratch_game.make_move(action)
                search_path.append(node)

            done += 1

            if scratch_game.winner is not None:
                backpropagate(search_path, 1)
                continue

            if id(node) in seen:
                done -= 1
                break

            seen.add(id(node))
            apply_virtual_loss(search_path, +1)

            paths.append(search_path)
            leaves.append(node)
            games.append(scratch_game)

        if not leaves:
            continue

        policies, values = predict_batch(games, nnet)

        for path, leaf, leaf_game, policy, value in zip(
            paths, leaves, games, policies, values
        ):
            apply_virtual_loss(path, -1)
            expand(leaf, leaf_game, policy)
            backpropagate(path, -float(value))

    action = select_action(game, root, training=False)

    return action, root