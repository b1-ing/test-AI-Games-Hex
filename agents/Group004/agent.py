from random import choice

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import torch
import os
from types import SimpleNamespace

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004.inference import predict_batch
from agents.Group004.mcts_new import run_mcts

WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")
SIMS = 200

class HexZeroAgent(AgentBase):
    """This class describes the default Hex agent. It will randomly send a
    valid move at each turn, and it will choose to swap with a 50% chance.

    The class inherits from AgentBase, which is an abstract class.
    The AgentBase contains the colour property which you can use to get the agent's colour.
    You must implement the make_move method to make the agent functional.
    You CANNOT modify the AgentBase class, otherwise your agent might not function.
    """

    def __init__(self, colour: Colour):
        super().__init__(colour)
        ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        try:
            torch.set_num_threads(min(8, len(os.sched_getaffinity(0)))) #ensure we are within limits of docker image
        except AttributeError:
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.nnet = HexNet(**ckpt["config"])
        self.nnet.load_state_dict(ckpt["net"])
        self.nnet.eval()
        self.cfg = SimpleNamespace(num_simulations=SIMS)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """The game engine will call this method to request a move from the agent.
        If the agent is to make the first move, opp_move will be None.
        If the opponent has made a move, opp_move will contain the opponent's move.
        If the opponent has made a swap move, opp_move will contain a Move object with x=-1 and y=-1,
        the game engine will alwhat so change your colour to the opponent colour.

        Args:
            turn (int): The current turn
            board (Board): The current board state
            opp_move (Move | None): The opponent's last move

        Returns:
            Move: The agent's move
        """
        try:
            game = self.convert_board(board)
            if turn == 2:
                if self.should_swap(game, self.nnet):
                    return Move(-1, -1)
            action, _ = run_mcts(self.cfg, game, self.nnet, training=False)
            return Move(*action)
        except Exception:
            import sys, traceback
            traceback.print_exc(file=sys.stderr)
            for row in board.tiles:  # never crash: play any empty cell
                for tile in row:
                    if tile.colour is None:
                        return Move(tile.x, tile.y)
    
 
    def should_swap(self, game, nnet):
        policies, values = predict_batch([game], nnet)

        value = values[0].item()

        return value < -0.3
    
    def convert_board(self, board):
        game = Hex()

        for row in board.tiles:
            for tile in row:
                if tile.colour is not None:
                    game.current_player = tile.colour
                    game.make_move((tile.x, tile.y))

        game.current_player = self.colour
        game.swap_available = (
            sum(tile.colour is not None
                for row in board.tiles
                for tile in row) == 1
            and self.colour == Colour.BLUE
        )

        return game