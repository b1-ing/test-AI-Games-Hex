import argparse
from pathlib import Path

import torch

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004 import mcts_new
from src.Colour import Colour
from types import SimpleNamespace


def load_net(path, size, channels, blocks):
    """Load a checkpoint's network weights onto the CPU for evaluation.

    The checkpoint must contain a "net" state dictionary. The supplied
    size, channels, and blocks must match the network used during training.

    Returns:
        A HexNet in evaluation mode.
    """

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = HexNet(**checkpoint["config"])
    net.load_state_dict(checkpoint["net"])
    return net.eval()


def play_game(red_net, blue_net, size, sims):
    """Play one game using the Group004 engine, without the swap rule.

    RED moves first. Each turn, the current player's network guides MCTS,
    and the move with the highest visit count is played. Exploration
    noise is disabled, and each turn starts a fresh search tree.

    Args:
        red_net: Network playing RED (connects top to bottom).
        blue_net: Network playing BLUE (connects left to right).
        size: Board width and height.

    Returns:
        A tuple of (winning Colour, number of moves played).

    Raises:
        RuntimeError: If MCTS selects a move rejected by the engine.
    """
    cfg = SimpleNamespace(num_simulations=sims) # mock config

    game = Hex(size)
    networks = {
        Colour.RED: red_net,
        Colour.BLUE: blue_net,
    }

    while game.winner is None:
        net = networks[game.current_player]
        with torch.inference_mode():
            _, root = mcts_new.run_mcts(cfg, game, net, training=False)

        move = max(root.children, key=lambda action: root.children[action].visit_count)
        if not game.make_move(move):
            raise RuntimeError(f"MCTS returned an illegal move: {move}")

    return game.winner, game.number_of_moves


def main():

    """Run a checkpoint comparison configured through command-line arguments.

    Load both networks and play an even number of games, alternating
    their colours so each starts equally often. Disable MCTS opening
    move sampling and print per-game results followed by the final score.
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_a", type=Path)
    parser.add_argument("checkpoint_b", type=Path)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--sims", type=int, default=100)
    parser.add_argument("--size", type=int, default=11)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    args = parser.parse_args()

    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number (at least 2)")
    if args.sims < 1:
        parser.error("--sims must be at least 1")

    mcts_new.NUM_SIMULATIONS = args.sims
    mcts_new.NUM_SAMPLING_MOVES = 0

    nets = [
        load_net(path, args.size, args.channels, args.blocks)
        for path in (args.checkpoint_a, args.checkpoint_b)
    ]
    wins = [0, 0]

    for index in range(args.games):
        red_index = index % 2
        blue_index = 1 - red_index
        print(
            f"Game {index + 1}/{args.games}: "
            f"RED={'AB'[red_index]}, BLUE={'AB'[blue_index]}",
            flush=True,
        )

        colour, moves = play_game(
            nets[red_index], nets[blue_index], args.size, args.sims
        )
        winner = red_index if colour == Colour.RED else blue_index
        wins[winner] += 1
        print(
            f"Winner: {'AB'[winner]} in {moves} moves | "
            f"A {wins[0]} - {wins[1]} B",
            flush=True,
        )

    print(f"\nFinal: A {wins[0]} - {wins[1]} B")
    print(f"A: {args.checkpoint_a}")
    print(f"B: {args.checkpoint_b}")


if __name__ == "__main__":
    main()