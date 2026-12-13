"""KataHex self-play generator: teacher data for agents/Group004/training/distill.py.

Each game: one first RED stone (70% from the 12 'fairest' cells by KataHex's raw value, 30% uniform), then KataHex plays
both sides with a short search. The first EARLY_SAMPLE moves after it are sampled from the visit distribution for
variety. A game stops when KataHex rates it decided (|v| >= STOP for STOP_STREAK moves in a row) or a side connects.

Output .npz in our replay-buffer conventions (every position followed by its 180-degree rotation):
  boards  int8 (N,11,11)  real frame, 0 empty / 1 RED / 2 BLUE
  players int8 (N,)       side to move (1 RED, 2 BLUE)
  pis     f16  (N,121)    visit distribution, ENCODED frame (transposed when BLUE to move)
  vs      f32  (N,)       search value for the side to move, in [-1, 1]
  zs      int8 (N,)       final result for the side to move (adjudicated if stopped early)

Usage: python kata_selfplay.py OUT.npz GAMES [PROCESSES] [VISITS] [SEED]
"""
import sys, os, time, json
import numpy as np
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kgtp import Kata
from kcoords import to_vertex, from_vertex
from hexref import HexBoard, RED, BLUE

N = 11
FAIR_CELLS, FAIR_FRAC = 12, 0.7
EARLY_SAMPLE, STOP, STOP_STREAK = 6, 0.97, 2


def search(k, colour):
    """kata-genmove_analyze -> (chosen vertex, {(r, c): visits}, visit-weighted value for the mover in [-1, 1])."""
    k.send(f"kata-genmove_analyze {colour} 100000")
    info, chosen = "", None
    while True:
        line = k.readline()
        if line.startswith("info "):
            info = line
        elif line.startswith("play "):
            chosen = line.split()[1]
            break
        elif line.startswith("?"):
            raise RuntimeError(line)
    k.readline()                                  # blank line ending the response
    visits, wsum, vsum = {}, 0, 0.0
    for seg in info.split("info ")[1:]:
        t = seg.split()
        mv, n = t[1], int(t[3])
        wr = float(t[t.index("winrate") + 1])
        wsum += n; vsum += n * wr
        if mv.lower() != "pass":
            visits[from_vertex(mv)] = n
    return chosen, visits, (2 * vsum / wsum - 1 if wsum else 0.0)


def worker(args):
    wid, games, visits_cfg, seed = args
    rng = np.random.default_rng(seed)
    k = Kata()
    k.cmd(f"boardsize {N}"); k.cmd(f"kata-set-param maxVisits {visits_cfg}")
    cells = [(r, c) for r in range(N) for c in range(N)]
    red_v = {}
    for cell in cells:                            # raw-net value for RED after each possible first stone
        k.cmd("clear_board"); k.cmd(f"play b {to_vertex(cell)}")
        ww, wl, _ = k.raw_nn()
        red_v[cell] = wl
    fair = sorted(cells, key=lambda c: abs(red_v[c] - 0.5))[:FAIR_CELLS]
    B, P, PI, V, Z, meta = [], [], [], [], [], []
    t0 = time.perf_counter()
    try:
        for gi in range(games):
            g = HexBoard(N); k.cmd("clear_board")
            pool = fair if rng.random() < FAIR_FRAC else cells
            first = pool[rng.integers(len(pool))]
            k.cmd(f"play b {to_vertex(first)}"); g.play(first)
            recs, streak, adjudicated = [], 0, 0
            while not g.winner:
                mover = g.to_move
                col = "b" if mover == RED else "w"
                chosen, vis, val = search(k, col)
                if vis:
                    pi = np.zeros((N, N), np.float32)
                    for (r, c), n in vis.items():
                        pi[r, c] = n
                    pi /= pi.sum()
                    recs.append((g.board.copy(), mover, (pi.T if mover == BLUE else pi).reshape(-1), val))
                streak = streak + 1 if abs(val) >= STOP else 0
                if streak >= STOP_STREAK or chosen.lower() == "pass" or not vis:
                    adjudicated = mover if val > 0 else (BLUE if mover == RED else RED)
                    break
                if g.moves - 1 < EARLY_SAMPLE:   # sample early moves from the visit distribution
                    keys = list(vis); w = np.array([vis[x] for x in keys], np.float64)
                    mv = keys[rng.choice(len(keys), p=w / w.sum())]
                else:
                    mv = from_vertex(chosen)
                if mv != from_vertex(chosen):     # genmove already played `chosen` on KataHex's board
                    k.cmd("undo"); k.cmd(f"play {col} {to_vertex(mv)}")
                g.play(mv)
            winner = g.winner or adjudicated
            for b, pid, pi, val in recs:
                B.append(b); P.append(pid); PI.append(pi); V.append(val); Z.append(1 if pid == winner else -1)
            meta.append({"first": list(first), "red_v": round(red_v[first], 3), "moves": g.moves,
                         "positions": len(recs), "winner": "RED" if winner == RED else "BLUE",
                         "adjudicated": not g.winner})
            if wid == 0 and (gi + 1) % 10 == 0:
                el = time.perf_counter() - t0
                print(f"  worker 0: {gi + 1}/{games} games, {len(B)} positions, {el / (gi + 1):.1f}s/game", flush=True)
    finally:
        k.close()
    return (np.array(B, np.int8).reshape(-1, N, N), np.array(P, np.int8), np.array(PI, np.float32).reshape(-1, N * N),
            np.array(V, np.float32), np.array(Z, np.int8), meta)


if __name__ == "__main__":
    out, games = sys.argv[1], int(sys.argv[2])
    par = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    visits = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else int(time.time()) % 100000
    per = [games // par + (1 if i < games % par else 0) for i in range(par)]
    print(f"KataHex self-play: {games} games, {par} processes, {visits} visits/move, seed {seed}", flush=True)
    t0 = time.perf_counter()
    with get_context("spawn").Pool(par) as pool:
        parts = list(pool.imap_unordered(worker, [(i, per[i], visits, seed * 100 + i) for i in range(par)]))
    B = np.concatenate([p[0] for p in parts]); P = np.concatenate([p[1] for p in parts])
    PI = np.concatenate([p[2] for p in parts]); V = np.concatenate([p[3] for p in parts])
    Z = np.concatenate([p[4] for p in parts]); meta = sum((p[5] for p in parts), [])
    dt = time.perf_counter() - t0
    boards = np.empty((2 * len(B), N, N), np.int8); boards[0::2], boards[1::2] = B, B[:, ::-1, ::-1]
    pis = np.empty((2 * len(B), N * N), np.float32)
    pis[0::2], pis[1::2] = PI, PI.reshape(-1, N, N)[:, ::-1, ::-1].reshape(-1, N * N)
    np.savez_compressed(out, boards=boards, players=np.repeat(P, 2), pis=pis.astype(np.float16),
                        vs=np.repeat(V, 2), zs=np.repeat(Z, 2))
    json.dump(meta, open(os.path.splitext(out)[0] + "_games.json", "w"))
    ent = float(np.mean(-(PI * np.log(np.clip(PI, 1e-12, 1))).sum(1)))
    print(f"{len(meta)} games, {len(B)} positions (+rotations) in {dt / 60:.1f} min "
          f"({len(meta) / dt * 3600:.0f} games/h, {len(B) / dt * 3600:.0f} positions/h)")
    print(f"RED won {np.mean([m['winner'] == 'RED' for m in meta]):.0%}; positions/game {len(B) / max(len(meta), 1):.1f}; "
          f"mean |v| {np.abs(V).mean():.2f}; share |v|<0.9 {np.mean(np.abs(V) < 0.9):.0%}; "
          f"policy entropy {ent:.2f}; top-move prob {PI.max(1).mean():.2f}; value sign = result {np.mean(np.sign(V) == Z):.0%}")
    print(f"saved {out}")
