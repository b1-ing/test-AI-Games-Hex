#what im doing is passing game state into neural network -> having the pre trained neural network find the most promising moves and stuff using policy and stuff -> passing that to mcts -> mcts returns selected move to me which i apply to hex and update game
#
# The network always sees the position from the side to move, and that side always
# connects top to bottom:
#     plane 0: stones of the side to move
#     plane 1: stones of the opponent
#     plane 2: all ones (lets the convolutions see the board edge through zero padding)
# RED connects top-bottom already. For BLUE (left-right) the board is transposed, so
# BLUE's goal also becomes top-bottom; the mask is transposed to match, and the policy
# is transposed back afterwards (decode_policy).
#
# encode() is the only encoder: predict_batch and the replay buffer both use it, so the
# net trains on exactly what it sees when it plays.

import numpy as np
import torch

from src.Colour import Colour

# Numeric ids used in arrays (network input, replay buffer). game_state uses Colour objects
# and None; board_array / colour_id convert at the boundary.
EMPTY, RED_ID, BLUE_ID = 0, 1, 2


def colour_id(c):
    """None / Colour / int -> 0, 1 (RED) or 2 (BLUE). Ints pass through unchanged."""
    if c is None:
        return EMPTY
    if isinstance(c, Colour):
        return c.value + 1          # Colour.RED = 0, Colour.BLUE = 1
    return int(c)


def board_array(board):
    """game.board (rows of None / Colour) -> (n, n) int8 array of 0 / 1 / 2."""
    if isinstance(board, np.ndarray):
        return board.astype(np.int8, copy=False)
    return np.array([[colour_id(cell) for cell in row] for row in board], dtype=np.int8)


# Convert board into network input
def encode(board, player):
    """Board(s) -> float32 network input from `player`'s view.

    board:  (n, n) array of 0 / 1 / 2, or a batch (B, n, n). Use board_array(game.board).
    player: the colour to move: Colour, or 1 / 2 (or a (B,) int array for a batch)
    returns (3, n, n), or (B, 3, n, n) for a batch
    """
    board = np.asarray(board, dtype=np.int8)
    if isinstance(player, Colour):
        player = colour_id(player)
    player = np.asarray(player, dtype=np.int8)[..., None, None]   # broadcast over the board
    own = board == player
    opp = (board != EMPTY) & ~own
    blue = player == BLUE_ID
    own = np.where(blue, np.swapaxes(own, -1, -2), own)
    opp = np.where(blue, np.swapaxes(opp, -1, -2), opp)
    return np.stack([own, opp, np.ones_like(own)], axis=-3).astype(np.float32)


# Create mask for legal moves (in encode()'s frame, so it lines up with the logits)
def get_legal_mask(game):
    mask = torch.tensor([
        [cell is None for cell in row]
        for row in game.board
    ])

    if game.current_player == Colour.BLUE:
        mask = mask.T

    return mask.flatten()


# Get policy and value from neural network
def predict_batch(games, nnet):
    """
    For TALIN!!!

    Called by MCTS to evaluate a batch of unexplored leaf game states.

    MCTS should collect non-terminal leaf states and pass them
    as a list of Hex objects. Each object must contain the current
    board and the player whose turn it is.

    The inference engine encodes each board, combines them into
    a batch and runs a single neural network forward pass.
    Illegal moves are masked before returning the probabilities.

    Args:
        games: A list of Hex game state objects.
        nnet:  the HexNet to evaluate with.

    Returns:
        policies: A numpy array of shape (B, n*n), where each row contains
                  the probabilities of playing at each of the n*n
                  board positions for a given game state.
                  Illegal moves have a probability of 0.
                  The probability of a move at (row, col) can be
                  accessed using policies[i][row * n + col].

        values: A numpy array of shape (B,), where each element represents
                how favourable the corresponding game state is for
                the player whose turn it is.
                +1 means a predicted win.
                -1 means a predicted loss.
                 0 means neither player is favoured.

    B is the number of game states passed to the inference engine.
    The predictions are returned in the same order as the input states.

    For each game state, MCTS should:
        1. Use policies[i] to prioritise which moves to explore
           when expanding the leaf node.
        2. Use values[i] to update the estimated values of the
           nodes along the path back to the root, accounting
           for the alternating player perspectives.

    If a game state already has a winner, MCTS should not send
    it to the inference engine. Instead, it should propagate
    the actual game result rather than a predicted value.
    """
    boards = []
    masks = []


    n = nnet.n
    if not games:
        return np.zeros((0, n * n), np.float32), np.zeros(0, np.float32)

    for game in games:
        board = board_array(game.board)
        boards.append(torch.from_numpy(encode(board, game.current_player)))
        masks.append(get_legal_mask(game))

    x = torch.stack(boards)
    mask = torch.stack(masks)

    nnet.eval()

    device = next(nnet.parameters()).device
    x = x.to(device)
    mask = mask.to(device)

    with torch.no_grad():
        logits, values = nnet(x)

        logits = logits.masked_fill(~mask, float("-inf"))
        policies = torch.softmax(logits, dim=1)

    # Convert policies back to original board coordinates
    policies = policies.cpu().numpy()
    values = values.cpu().numpy()

    for i, game in enumerate(games):
        if game.current_player == Colour.BLUE:
            policies[i] = policies[i].reshape(n, n).T.reshape(n * n)

    return policies.astype(np.float32), values.astype(np.float32)


# ---------------------------------------------------------------- batch-friendly prediction
#
# Added for batched (GPU) self-play. predict_batch above is unchanged and still what the
# agent uses. predict_arrays gives the SAME results (checked by
# tests/test_training.py::test_predict_arrays_matches_predict_batch) but builds the whole
# batch with numpy instead of a Python loop per game: at 128-256 positions per call the
# per-game mask code above would take longer than the GPU's own forward pass.

def predict_arrays(boards, players, nnet):
    """Batch prediction from int arrays.

    boards:  (B, n, n) int8 of 0 / 1 (RED) / 2 (BLUE)   (board_array(game.board) per game)
    players: (B,) side to move, 1 (RED) or 2 (BLUE)
    Returns (policies, values) exactly as predict_batch: numpy, board frame, illegal = 0.
    """
    n = nnet.n
    boards = np.asarray(boards, dtype=np.int8)
    players = np.asarray(players, dtype=np.int8)
    if len(boards) == 0:
        return np.zeros((0, n * n), np.float32), np.zeros(0, np.float32)

    blue = players == BLUE_ID                                    # (B,)
    # legal moves = empty cells, in encode()'s frame (transposed for BLUE), all at once
    empty = boards == EMPTY
    mask = np.where(blue[:, None, None], np.swapaxes(empty, 1, 2), empty).reshape(len(boards), -1)

    device = next(nnet.parameters()).device
    x = torch.from_numpy(encode(boards, players)).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask).to(device, non_blocking=True)

    nnet.eval()
    with torch.no_grad():
        logits, values = nnet(x)
        logits = logits.masked_fill(~mask_t, float("-inf"))
        policies = torch.softmax(logits, dim=1)

    policies = policies.cpu().numpy().reshape(-1, n, n)
    policies[blue] = policies[blue].transpose(0, 2, 1)           # back to board frame for BLUE
    return policies.reshape(-1, n * n).astype(np.float32), values.cpu().numpy().astype(np.float32)


class InferenceEngine:
    """Holds one net, so MCTS can call evaluate(games) without passing the net around.

    coach.make_evaluate passes engine.predict_batch to self-play as `evaluate`;
    the agent builds one from best.pt.
    """

    def __init__(self, nnet):
        self.nnet = nnet.eval()   # BatchNorm must be in eval mode outside training

    def predict_batch(self, games):
        return predict_batch(games, self.nnet)

    def predict_fast(self, games):
        """Same results as predict_batch, via predict_arrays (batched GPU self-play)."""
        boards = np.stack([board_array(g.board) for g in games]) if games else np.zeros((0, 0, 0), np.int8)
        players = np.array([colour_id(g.current_player) for g in games], dtype=np.int8)
        return predict_arrays(boards, players, self.nnet)
