"""Plain UCT Monte Carlo Tree Search for Hex (no heuristics, random rollouts).

Works against the Hex class in game_state.py, using only:
    clone(), make_move(cell), winner, current_player, board, SIZE

Each iteration runs four phases:
    select -> expand -> rollout -> backpropagate
and the move played is the root child with the most visits.

THIS REALLY SHOULD BE IN C++
"""
import math
import random

from agents.Group004.game_state import Hex


def legal_moves(state):
    """All empty cells, or [] if the game is over."""
    if state.winner is not None:
        return []
    return [(r, c) for r in range(state.SIZE) for c in range(state.SIZE)
            if state.board[r][c] is None]


class Node:
    """A position in the search tree, reached by `move` played by `player`."""

    def __init__(self, parent, move, player, state):
        self.parent = parent
        self.move = move                    # the move that led here
        self.player = player                # who played it (None at root)
        self.children = []
        self.untried = legal_moves(state)   # moves not yet expanded
        self.N = 0                          # visit count
        self.W = 0.0                        # wins for self.player


def ucb(child, c=1.41):
    """UCB1 score: win rate (exploit) + bonus for rarely visited moves (explore)."""
    exploit = child.W / child.N
    explore = c * math.sqrt(math.log(child.parent.N) / child.N)
    return exploit + explore


def select(node, state, c):
    """Descend through fully expanded nodes, always taking the best UCB child.

    W is stored from the mover's perspective, so `max` picks the best move for
    whichever player is choosing at each level.
    """
    while not node.untried and node.children:
        node = max(node.children, key=lambda ch: ucb(ch, c))
        state.make_move(node.move)
    return node


def expand(node, state):
    """Add one untried move as a new child. Terminal nodes are returned as-is."""
    if not node.untried:
        return node
    move = node.untried.pop(random.randrange(len(node.untried)))
    player = state.current_player  # read before make_move; it won't switch on a win
    state.make_move(move)
    child = Node(node, move, player, state)
    node.children.append(child)
    return child


def rollout(state):
    """Play uniformly random moves until someone wins. Returns the winner."""
    while state.winner is None:
        state.make_move(random.choice(legal_moves(state)))
    return state.winner


def backpropagate(node, winner):
    """Credit the result to every node on the path back to the root."""
    while node is not None:
        node.N += 1
        if node.player == winner:
            node.W += 1
        node = node.parent


def best_move(root):
    """Most-visited root child: more robust than highest win rate."""
    return max(root.children, key=lambda ch: ch.N).move


def mcts_search(root_state, iters=1000, c=1.41, root=None):
    """Run UCT from root_state and return (move, root).

    Pass a previous `root` (see advance_root) to reuse its subtree's statistics.
    """
    if root is None:
        root = Node(None, None, None, root_state)
    for _ in range(iters):
        state = root_state.clone()   # scratch board; the real game is untouched
        node = select(root, state, c)
        node = expand(node, state)
        winner = rollout(state)
        backpropagate(node, winner)
    return best_move(root), root


def advance_root(root, *moves):
    """Follow `moves` down the tree and make that node the new root.

    Returns None if any move leads somewhere the search never explored.
    """
    for move in moves:
        if root is None:
            return None
        root = next((ch for ch in root.children if ch.move == move), None)
    if root is not None:
        root.parent = None
    return root


# ---------------------------------------------------------------- PUCT (AlphaZero-style)
#
# Simple version: one leaf per net call (batch 1), enough for the 5x5 smoke test.
# Used by training/selfplay.py:  visits, root = search(game, evaluate, sims, noise, root)
#
# evaluate(list_of_games) -> (policies, values), as InferenceEngine.predict_batch:
#   policies[i][row * n + col] = prior for (row, col) in board frame
#   values[i] in [-1, 1] from the view of the side to move in games[i]
#
# Sign convention: child.W is stored from the view of the player who MADE the move into
# that child (= the side to move at its parent), so a parent simply picks the child with
# the highest Q + U. Backup flips the sign at every level.

class PNode:
    __slots__ = ("prior", "base_prior", "N", "W", "children", "expanded")

    def __init__(self, prior):
        self.prior = prior          # P used in the PUCT score (may include root noise)
        self.base_prior = prior     # P from the net, kept so root noise is not compounded
        self.N = 0
        self.W = 0.0
        self.children = {}          # move -> PNode
        self.expanded = False


def _expand(node, state, policy):
    """Create one child per legal move, with priors renormalised over the legal moves."""
    n = state.SIZE
    moves = legal_moves(state)
    priors = [float(policy[r * n + c]) for r, c in moves]
    total = sum(priors)
    if total <= 0:                  # net put no mass on legal moves: fall back to uniform
        priors, total = [1.0] * len(moves), float(len(moves))
    for move, p in zip(moves, priors):
        node.children[move] = PNode(p / total)
    node.expanded = True


def _select_child(node, c_puct):
    sqrt_n = math.sqrt(node.N)
    best, best_score = None, -float("inf")
    for move, ch in node.children.items():
        q = ch.W / ch.N if ch.N else 0.0
        score = q + c_puct * ch.prior * sqrt_n / (1 + ch.N)
        if score > best_score:
            best, best_score = (move, ch), score
    return best


def _add_root_noise(root, alpha, eps, rng):
    noise = rng.dirichlet([alpha] * len(root.children))
    for ch, eta in zip(root.children.values(), noise):
        ch.prior = (1 - eps) * ch.base_prior + eps * float(eta)


# ---------------------------------------------------------------- search, split into steps
#
# Batched GPU self-play (training/selfplay.py) runs many games' searches in lockstep:
# every game walks to a leaf, ALL leaves go to the net in one call, then every game
# expands and backs up its leaf. That needs the steps of one simulation as separate
# functions. search() below is built from exactly these steps, so the single-game path
# and the batched path share the same code (and the same tests).

def expand_root(root, game, policy):
    """Search step: give an unexpanded root its children, using the net's `policy` for `game`."""
    _expand(root, game, policy)


def set_root_priors(root, noise, rng, dirichlet_alpha=0.3, dirichlet_eps=0.25):
    """Search step: before each move's simulations, mix fresh Dirichlet noise into the root's
    priors (self-play), or restore the net's priors (no noise). Always starts from base_prior,
    so noise never compounds on a reused root."""
    if noise:
        _add_root_noise(root, dirichlet_alpha, dirichlet_eps, rng)
    else:
        for ch in root.children.values():
            ch.prior = ch.base_prior


def select_leaf(root, game, c_puct):
    """Search step 1 of a simulation: walk from the root to a leaf by the PUCT score.

    Plays the moves on a clone of `game` (the real game is never touched).
    Returns (state, path): the position at the leaf, and the nodes from root to leaf.
    If state.winner is set, the leaf is terminal: call backup(path, 1.0), no net call.
    Otherwise evaluate `state` and call expand_and_backup.
    """
    state = game.clone()
    node, path = root, [root]
    while node.expanded and node.children:
        move, node = _select_child(node, c_puct)
        state.make_move(move)
        path.append(node)
    return state, path


def backup(path, value):
    """Search step 2b: add `value` along the path. `value` is from the view of the player who
    moved INTO the leaf (path[-1]); the sign flips at every level going up, because each
    node's W is from the view of whoever moved into that node."""
    for nd in reversed(path):
        nd.N += 1
        nd.W += value
        value = -value


def expand_and_backup(path, state, policy, value):
    """Search step 2a (non-terminal leaf): expand the leaf with the net's `policy`, then back up.
    `value` is the net's value for the side to move at `state`, so it is negated for backup."""
    _expand(path[-1], state, policy)
    backup(path, -float(value))


def root_visits(root):
    """{(row, col): visit count} for the root's children that were visited."""
    return {move: ch.N for move, ch in root.children.items() if ch.N > 0}


def search(game, evaluate, sims, noise=False, root=None, c_puct=1.5,
           dirichlet_alpha=0.3, dirichlet_eps=0.25, rng=None):
    """Run `sims` PUCT simulations from `game` (never modified). Returns (visits, root).

    visits: {(row, col): visit count} for the root's children that were visited.
    root:   pass advance(root, move) back in next time to reuse the subtree.
    (Built from the step functions above; the batched driver calls the same steps.)
    """
    if game.winner is not None:
        return {}, root
    if root is None:
        root = PNode(1.0)
    if not root.expanded:
        policies, _ = evaluate([game])
        expand_root(root, game, policies[0])
    if noise and rng is None:
        import numpy as np
        rng = np.random.default_rng()
    set_root_priors(root, noise, rng, dirichlet_alpha, dirichlet_eps)   # fresh every call

    for _ in range(sims):
        state, path = select_leaf(root, game, c_puct)
        if state.winner is not None:
            backup(path, 1.0)           # the player who just moved has won
        else:
            policies, values = evaluate([state])
            expand_and_backup(path, state, policies[0], values[0])

    return root_visits(root), root


def advance(root, move):
    """The subtree after `move`, to pass to the next search(); None if never expanded."""
    if root is None:
        return None
    return root.children.get(move)


class RandomPlayer:
    """Trivial adversary for testing."""

    def choose(self, game):
        return random.choice(legal_moves(game))


def play(adversary, bot_player=1, iters=1000, reuse_tree=True, verbose=True):
    """Play one game of the MCTS bot against `adversary`. Returns the winner."""
    game = Hex()
    root = None
    my_move = None
    while game.winner is None:
        if game.current_player == bot_player:
            move, root = mcts_search(game, iters, root=root)
            my_move = move
        else:
            move = adversary.choose(game)
            if reuse_tree and root is not None and my_move is not None:
                root = advance_root(root, my_move, move)
            else:
                root = None
        mover = game.current_player
        game.make_move(move)
        if verbose:
            print(f"player {mover} -> {move}")
    if verbose:
        print(f"winner: player {game.winner}")
    return game.winner


if __name__ == "__main__":
    play(RandomPlayer(), bot_player=1, iters=500)
