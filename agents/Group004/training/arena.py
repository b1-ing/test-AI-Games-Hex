import argparse
import random
from pathlib import Path

import torch

from agents.Group004.game_state import Hex
from agents.Group004.net import HexNet
from agents.Group004 import mcts_new
from src.Colour import Colour
from types import SimpleNamespace


def load_net(path):
    """Load a checkpoint's network weights onto the CPU for evaluation.

    The checkpoint must contain a "net" state dictionary and a "config"
    dictionary specifying the network's size, channels, and blocks.
    The network is constructed using this saved configuration.

    Returns:
        A HexNet in evaluation mode.
    """

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = HexNet(**checkpoint["config"])
    net.load_state_dict(checkpoint["net"])
    return net.eval()


def play_game(red_net, blue_net, size, sims, opening_moves=2, rng=None):
    """Play one game using the Group004 engine, without the swap rule.

    RED moves first. Opening moves are sampled uniformly from legal cells
    to vary the positions evaluated. Afterwards, the current player's
    network guides MCTS and the most-visited move is played. Exploration
    noise is disabled, and each search starts a fresh tree.

    Args:
        red_net: Network playing RED (connects top to bottom).
        blue_net: Network playing BLUE (connects left to right).
        size: Board width and height.
        sims: MCTS simulations per move after the opening.
        opening_moves: Number of random opening moves; zero disables them.
        rng: Optional random.Random instance, shared across games so a
            seeded match is repeatable without resetting each opening.

    Returns:
        A tuple of (winning Colour, number of moves played).

    Raises:
        RuntimeError: If MCTS selects a move rejected by the engine.
    """
    cfg = SimpleNamespace(num_simulations=sims) # mock config
    rng = rng if rng is not None else random.Random()

    game = Hex(size)
    networks = {
        Colour.RED: red_net,
        Colour.BLUE: blue_net,
    }

    while game.winner is None:
        if game.number_of_moves < opening_moves:
            legal_moves = [
                (row, col)
                for row in range(size)
                for col in range(size)
                if game.is_valid_move((row, col))
            ]
            move = rng.choice(legal_moves)
        else:
            net = networks[game.current_player]
            with torch.inference_mode():
                move, _ = mcts_new.run_mcts(cfg, game, net, training=False)
        if not game.make_move(move):
            raise RuntimeError(f"Selected an illegal move: {move}")

    return game.winner, game.number_of_moves


def main():

    """Run a checkpoint comparison configured through command-line arguments.

    Load both networks and play an even number of games, alternating
    their colours so each starts equally often. Randomize the opening,
    then use deterministic MCTS move selection. Print per-game results
    followed by the final score.
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_a", type=Path)
    parser.add_argument("checkpoint_b", type=Path)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--size", type=int, default=11)
    # parser.add_argument("--channels", type=int, default=64)
    # parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--opening-moves", type=int, default=2,
                        help="Random legal opening moves per game (default: 2; 0 disables)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed for reproducible opening sequences")
    args = parser.parse_args()

    if args.games < 2 or args.games % 2:
        parser.error("--games must be a positive even number (at least 2)")
    if args.sims < 1:
        parser.error("--sims must be at least 1")
    if not 0 <= args.opening_moves <= args.size * args.size:
        parser.error("--opening-moves must be between 0 and size squared")

    rng = random.Random(args.seed)

    nets = [
        load_net(path)
        for path in (args.checkpoint_a, args.checkpoint_b)
    ]
    
    # make sure the sizes match
    if (nets[0].n!=args.size or nets[1].n!=args.size):
        parser.error("--size must match both checkpoints' board size")
    
    wins = [0, 0]

    for index in range(args.games):
        # alternate which network is playing with red.
        red_index = index % 2
        blue_index = 1 - red_index
        print(
            f"Game {index + 1}/{args.games}: "
            f"RED={'AB'[red_index]}, BLUE={'AB'[blue_index]}",
            flush=True,
        )

        colour, moves = play_game(
            nets[red_index], nets[blue_index], args.size, args.sims,
            opening_moves=args.opening_moves, rng=rng,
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