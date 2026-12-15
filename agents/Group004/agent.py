
from random import choice

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import torch
import os
from types import SimpleNamespace
from agents.Group004.timing_profiler import profile_move

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet, fold_bn
from agents.Group004.inference import (
    predict_batch,
    get_opening_move,
    should_swap_opening
)
from agents.Group004.mcts_new import run_mcts
from agents.Group004.mcts_fast import advance_tree, run_mcts_batched
from agents.Group004.tactics import tactical_move

WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "best.pt")
ENABLE_TIMING = True

# chose between 'FULL'(Deterministic profiling of individual function calls - high overhead)
# 'TIMING' ( Lightweight component-level timing for main function calls we want to be monitored with minimal overhead)
# 'OFF' No profiling
PROFILING_MODE = "OFF"

SIMS = 600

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
        fold_bn(self.nnet)
        self.cfg = SimpleNamespace(num_simulations=SIMS)
        self.reply_tree=None

    @profile_move(mode=PROFILING_MODE if ENABLE_TIMING else "OFF")
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        previous_tree=self.reply_tree
        self.reply_tree=None
        # try:
            # P1: Select a precomputed opening move
        if turn == 1:
            return Move(*get_opening_move())

        game = self.convert_board(board)

        # P2: Use the precomputed swap strategy
        if turn == 2:
            if should_swap_opening(game):
                return Move(-1, -1)

        opp = (opp_move.x, opp_move.y) if opp_move is not None and opp_move.x >= 0 else None
        quick = tactical_move(game, opp)
        if quick is not None:
            return Move(*quick)

        # Normal MCTS search
        root = advance_tree(previous_tree, opp)
        action, root = run_mcts_batched(self.cfg, game, self.nnet, batch_size=16, root=root)
        self.reply_tree = advance_tree(root, action)

        return Move(*action)

        # need to uncomment for submission
        # except Exception:
        #     import traceback, sys
        #     traceback.print_exc(file=sys.stderr)
        #     for row in board.tiles:
        #         for tile in row:
        #             if tile.colour is None:
        #                 return Move(tile.x, tile.y)

                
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
