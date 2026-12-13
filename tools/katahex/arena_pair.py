"""Checkpoint vs checkpoint with the agent's search (batched MCTS + win/block tactics), paired openings.

Games 2k and 2k+1 share the same random opening (OPEN stones) with colours swapped, so colour advantage cancels.
Runs games in parallel processes. Prints a Wilson 95% interval for A's score.

Usage (repo root): python tools/katahex/arena_pair.py A.pt B.pt [--games 40] [--sims 600] [--procs 6] [--threads 2]
"""
import sys, os, time, random, math, argparse
from multiprocessing import get_context

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
A = {}


def init(a_path, b_path, sims, threads):
    import torch
    from types import SimpleNamespace
    from agents.Group004.net import HexNet
    torch.set_num_threads(threads)
    for key, path in (("A", a_path), ("B", b_path)):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = HexNet(**ck["config"]); m.load_state_dict(ck["net"]); m.eval()
        A[key] = m
    A["cfg"] = SimpleNamespace(num_simulations=sims)


def play(args):
    i, n_open, seed = args
    import torch
    from agents.Group004.game_state import Hex
    from agents.Group004.mcts_new import run_mcts_batched
    from agents.Group004.tactics import tactical_move
    from src.Colour import Colour
    rng = random.Random(f"{seed}-pair-{i // 2}")
    g = Hex()
    for _ in range(n_open):
        g.make_move(rng.choice([(r, c) for r in range(11) for c in range(11) if g.board[r][c] is None]))
    a_colour = Colour.RED if i % 2 == 0 else Colour.BLUE
    t = {"A": 0.0, "B": 0.0}; last = None
    while g.winner is None:
        who = "A" if g.current_player == a_colour else "B"
        s = time.perf_counter()
        with torch.inference_mode():
            mv = tactical_move(g, last) or run_mcts_batched(A["cfg"], g, A[who], 16)[0]
        t[who] += time.perf_counter() - s
        g.make_move(mv); last = mv
    return i, ("A" if g.winner == a_colour else "B"), a_colour.name, g.number_of_moves, t


def wilson(w, n, z=1.96):
    p = w / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--games", type=int, default=40); ap.add_argument("--sims", type=int, default=600)
    ap.add_argument("--open", type=int, default=2); ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.games % 2:
        ap.error("--games must be even (paired openings)")
    os.chdir(REPO)
    print(f"A = {a.a}\nB = {a.b}\n{a.games} games, {a.sims} sims, {a.open} random opening stones, paired", flush=True)
    wins = done = 0; red = {"A": 0, "B": 0}; pairs = {}
    tt = {"A": 0.0, "B": 0.0}
    with get_context("spawn").Pool(a.procs, initializer=init, initargs=(a.a, a.b, a.sims, a.threads)) as pool:
        for i, winner, col, moves, t in pool.imap_unordered(play, [(i, a.open, a.seed) for i in range(a.games)]):
            done += 1; wins += winner == "A"; tt["A"] += t["A"]; tt["B"] += t["B"]
            pairs.setdefault(i // 2, []).append(winner)
            print(f"game {i:3d}: A as {col:4s} -> {winner} wins ({moves} moves)", flush=True)
            if done % 10 == 0 or done == a.games:
                lo, hi = wilson(wins, done)
                print(f"UPDATE {done}/{a.games}: A {wins} - {done - wins} B ({wins / done:.0%}, 95% {lo:.0%}-{hi:.0%}); "
                      f"time A {tt['A']:.0f}s B {tt['B']:.0f}s", flush=True)
    full = [p for p in pairs.values() if len(p) == 2]
    print(f"pairs: A won both {sum(p == ['A', 'A'] for p in full)}, B won both {sum(p == ['B', 'B'] for p in full)}, "
          f"split {sum(p[0] != p[1] for p in full)}")
