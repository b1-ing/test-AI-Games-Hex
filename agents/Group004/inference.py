
# might implement cache for already evaluated board states that mcts sends

import numpy as np
import torch
from src.Colour import Colour
import json
from pathlib import Path
from functools import lru_cache
from random import choice
OPENING_BOOK_PATH = Path(__file__).parent / "opening_book.json"


EMPTY, RED_ID, BLUE_ID = 0, 1, 2

def colour_id(c):
    if c is None:
        return 0
    if isinstance(c, Colour):
        return c.value + 1
    return int(c)


def board_array(board):
    if isinstance(board, np.ndarray):
        return board.astype(np.int8, copy=False)

    return np.array([
        [colour_id(cell) for cell in row]
        for row in board
    ], dtype=np.int8)


def encode(board, player):
    board = board_array(board)
    if isinstance(player, Colour):
        player = colour_id(player) # whos playing?

    single = board.ndim == 2
    if single:
        board = board[None]
    player = np.broadcast_to(np.asarray(player, dtype=np.int8), board.shape[:1])

    blue = player == BLUE_ID  # one True/False per board
    board = np.where(blue[:, None, None], np.swapaxes(board, 1, 2), board)  # all the blue boards transposed

    p = player[:, None, None]
    player_board = (board == p).astype(np.float32)

    opponent = 3 - p
    opponent_board = (board == opponent).astype(np.float32)
    edge_board = np.ones_like(player_board)

    x = np.stack([player_board, opponent_board, edge_board], axis=1)

    return x[0] if single else x


def get_legal_mask(game,board):

    if game.current_player == Colour.BLUE:
        board = board.T

    return (board == 0).flatten()


def predict_batch(games, nnet):
    """
For TALIN!!!

Called by MCTS to evaluate a batch of unexplored leaf game states
using the trained neural network.

MCTS should collect non-terminal leaf states and pass them as a
list of Hex objects, along with the neural network (nnet).

The inference engine:
    1. Converts each game board into a NumPy array.
    2. Encodes each board into three channels:
       - Channel 1: Current player's pieces (1 = occupied, 0 = otherwise).
       - Channel 2: Opponent's pieces (1 = occupied, 0 = otherwise).
       - Channel 3: Board boundaries (1 = interior, 0 = edge cells).
    3. Transposes Blue's board so the neural network always
       evaluates positions from a top-to-bottom perspective.
    4. Combines the encoded boards into a single batch.
    5. Converts the batch into PyTorch tensors and transfers
       it to the neural network's device (CPU or GPU).
    6. Runs one neural network forward pass using inference mode.
    7. Masks illegal moves and applies softmax to obtain probabilities.
    8. Transposes Blue's policy predictions back to the original
       board coordinates before returning them.

Args:
    games: A list of non-terminal Hex game states to evaluate.
           Each state contains the board and current player.

    nnet: The neural network instance used for inference.
          The network should already have its weights loaded.

Returns:
    policies: NumPy array of shape (B, 121), dtype float32.
              Each row contains the predicted probabilities
              for all 121 possible board positions.

              Illegal moves have probability 0.
              Probabilities correspond to the original board coordinates.

              To access the probability of a move at (row, col):

                  policies[i][row * 11 + col]

    values: NumPy array of shape (B,), normally dtype float32.
            Each value estimates how favourable the position is
            for the current player:

                +1 = predicted win
                 0 = neutral position
                -1 = predicted loss

B represents the number of game states in the batch.
The predictions are returned in the same order as the input states.

MCTS should:
    1. Collect unexplored, non-terminal leaf states.
    2. Call predict_batch(games, nnet).
    3. Use policies[i] as prior probabilities to guide exploration
       of possible moves from state i.
    4. Use values[i] to backpropagate the estimated outcome
       through the search tree, accounting for alternating
       player perspectives.

Terminal states should not be passed to this function.
MCTS should use the actual game result instead.

The swap action is not included in the 121 policy outputs.
MCTS or the agent must handle swapping separately.

This function does not train the neural network, update its
weights, run MCTS simulations or select the final move.
"""
    if not games:
        return np.empty((0, nnet.n * nnet.n), dtype=np.float32), np.empty((0,), dtype=np.float32)
    boards = np.stack([board_array(game.board) for game in games])
    players = np.array([colour_id(game.current_player) for game in games], np.int8)

    return predict_arrays(boards, players, nnet)




# for gpu-friendly batch prediction for training

def predict_arrays(boards, players, nnet):

    n = nnet.n
    boards = np.asarray(boards, np.int8)
    players = np.asarray(players, np.int8)

    if len(boards)==0:
        return (
            np.empty((0, n * n), dtype=np.float32),
            np.empty((0,), dtype=np.float32)
        )

    xp = encode(boards, players)
    masks = (xp[:, 0] + xp[:, 1] == 0).reshape(len(boards), -1)

    device = next(nnet.parameters()).device
    x = torch.from_numpy(xp).to(device)
    mask = torch.from_numpy(masks).to(device)

    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, values = nnet(x)
        logits = logits.float().masked_fill(~mask, float("-inf"))
        values = values.float()
        policies = torch.softmax(logits, dim=1)

    policies = policies.cpu().numpy().reshape(-1, n, n)
    values = values.cpu().numpy().reshape(-1)

    blue = players == BLUE_ID  # replaces the games / Colour.BLUE loop
    policies[blue] = policies[blue].transpose(0, 2, 1)

    return policies.reshape(-1, n*n), values





@lru_cache(maxsize=1)
def load_opening_book():
    with open(OPENING_BOOK_PATH, "r") as f:
        book = json.load(f)

    opening_moves = [
        tuple(move) for move in book["opening_moves"]
    ]

    swap_positions = {
        tuple(move) for move in book["swap_positions"]
    }

    return opening_moves, swap_positions


def get_opening_move():
    opening_moves, _ = load_opening_book()

    return choice(opening_moves)


def should_swap_opening(game):
    _, swap_positions = load_opening_book()

    for r in range(game.SIZE):
        for c in range(game.SIZE):
            if game.board[r][c] == Colour.RED:
                return (r, c) in swap_positions

    return False