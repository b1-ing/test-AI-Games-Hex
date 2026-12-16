"""Label OUR self-play positions with KataHex (raw network, or a short search with --visits): teacher data.

Reads replay buffers written by agents/Group004/training/buffer.py (runs/11x11_exp/buffer.npz, or the copies in
runs/label_pool/), keeps each distinct position once (a position and its 180-degree rotation count as one), sets it up
in KataHex and asks its raw network (kata-raw-nn, no search) for a move distribution and a win estimate.

Output .npz, same conventions as kata_selfplay.py / our replay buffer (each position followed by its rotation):
  boards  int8 (N,11,11)  real frame, 0 empty / 1 RED / 2 BLUE
  players int8 (N,)       side to move (1 RED, 2 BLUE)
  pis     f16  (N,121)    KataHex raw policy, ENCODED frame (transposed when BLUE to move), zero on occupied cells
  vs      f32  (N,)       KataHex raw value for the side to move, in [-1, 1]
  zs      int8 (N,)       result of OUR self-play game for the side to move (for mixing into value targets)

Usage:
  python kata_label.py --check BUFFER.npz [--limit 60]           verify policy layout / perspective vs KataHex search
  python kata_label.py OUT.npz BUFFER.npz [BUFFER2.npz ...] [--procs 8] [--limit N] [--seed 0]
  python kata_label.py OUT.npz runs/label_pool/*.npz --early-stones 20 --late-frac 0.35     (stratified sample)
One process per GPU is usually fastest: KataHex's raw-net calls are batch 1, so extra processes just queue
(measured on an RTX 4050: 63 positions/s with 1 process, 52/s with 4).
Engine paths come from KATAHEX_BIN / KATAHEX_MODEL / KATAHEX_CFG (see kgtp.py).
"""
import argparse, os, sys, time
import numpy as np
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kgtp import Kata
from kcoords import to_vertex, from_vertex

N = 11
RED, BLUE = 1, 2


# ---------------------------------------------------------------- reading buffers
def load_positions(paths):
    """Distinct (board, player, z) from one or more buffer .npz files; rotation pairs and repeats removed."""
    seen, B, P, Z = set(), [], [], []
    for path in paths:
        with np.load(path) as d:
            size = int(d["size"]) if "size" in d else len(d["boards"])
            boards, players, zs = d["boards"][:size], d["players"][:size], d["zs"][:size]
        for b, p, z in zip(boards, players, zs):
            if not (b == 0).any():
                continue
            key = bytes([p]) + min(b.tobytes(), b[::-1, ::-1].tobytes())
            if key in seen:
                continue
            seen.add(key); B.append(b); P.append(p); Z.append(z)
    return np.array(B, np.int8).reshape(-1, N, N), np.array(P, np.int8), np.array(Z, np.int8)


# ---------------------------------------------------------------- talking to KataHex
def setup_commands(board, mover):
    """GTP commands that recreate `board` with `mover` to play next: KataHex's next player is the opposite of the
    last stone played, so stones are interleaved and the sequence ends with the other colour. None if impossible."""
    stones = {"b": [to_vertex((r, c)) for r, c in zip(*np.nonzero(board == RED))],
              "w": [to_vertex((r, c)) for r, c in zip(*np.nonzero(board == BLUE))]}
    last = "w" if mover == RED else "b"           # the colour that must have moved last
    other = "b" if last == "w" else "w"
    if not stones[last]:
        return None
    # build backwards: last, other, last, other, ... while both colours remain; surplus stones go first
    rev, turn = [], last
    while stones[last] or stones[other]:
        col = turn if stones[turn] else (other if turn == last else last)
        rev.append(f"play {col} {stones[col].pop()}")
        turn = other if turn == last else last
    return ["clear_board"] + rev[::-1]


def read_response(k):
    out = []
    while True:
        line = k.readline()
        if line == "" and out:
            break
        if line != "" or out:
            out.append(line)
    resp = "\n".join(out)
    if resp.startswith("?"):
        raise RuntimeError(f"katahex error: {resp}")
    return resp[1:].strip()


def raw_eval(k, board, mover):
    """(policy 11x11 in our real frame, value for the mover) from KataHex's raw net. Commands are sent in one write."""
    cmds = setup_commands(board, mover)
    if cmds is None:
        return None
    k.send("\n".join(cmds + ["kata-raw-nn 0"]))
    for _ in cmds:
        read_response(k)
    lines = read_response(k).splitlines()
    ww = float(next(l.split()[1] for l in lines if l.startswith("whiteWin ")))
    wl = float(next(l.split()[1] for l in lines if l.startswith("whiteLoss ")))
    i = lines.index("policy")
    vals = " ".join(lines[i + 1:i + 1 + N]).split()
    pol = np.array([0.0 if v == "NAN" else float(v) for v in vals], np.float64).reshape(N, N)  # rows top->bottom
    pol[board != 0] = 0.0
    s = pol.sum()
    if s <= 0:
        return None
    v = (wl - ww) if mover == RED else (ww - wl)
    return (pol / s).astype(np.float32), float(v)


def search_eval(k, board, mover):
    """KataHex search on the position raw_eval just set up -> (visit distribution 11x11 real frame, value for the
    mover). Visits come from kata-set-param maxVisits. The searched move is undone afterwards."""
    k.send(f"kata-genmove_analyze {'b' if mover == RED else 'w'} 100000")
    info = ""
    while True:
        line = k.readline()
        if line.startswith("info "):
            info = line
        elif line.startswith("play "):
            break
        elif line.startswith("?"):
            raise RuntimeError(line)
    k.readline()                                   # blank line ending the response
    k.cmd("undo", check=False)
    pol = np.zeros((N, N), np.float64); wsum = vsum = 0.0
    for seg in info.split("info ")[1:]:
        t = seg.split()
        mv, n = t[1], int(t[3])
        wr = float(t[t.index("winrate") + 1])      # for the side to move
        wsum += n; vsum += n * wr
        if mv.lower() != "pass":
            r, c = from_vertex(mv)
            if board[r, c] == 0:
                pol[r, c] += n
    if pol.sum() <= 0 or wsum <= 0:
        return None
    return (pol / pol.sum()).astype(np.float32), float(2 * vsum / wsum - 1)


# ---------------------------------------------------------------- labelling
def worker(args):
    wid, boards, players, visits, search_below, search_frac, seed = args
    rng = np.random.default_rng(seed)
    k = Kata(); k.cmd(f"boardsize {N}")
    if visits:
        k.cmd(f"kata-set-param maxVisits {visits}")
    pis, vs, ok, searched = [], [], [], []
    t0 = time.perf_counter()
    try:
        for j, (b, p) in enumerate(zip(boards, players)):
            r = raw_eval(k, b, int(p))
            if r is None:
                ok.append(False); searched.append(False); pis.append(np.zeros((N, N), np.float32)); vs.append(0.0)
                continue
            pol, v = r
            did = False
            # search the undecided positions (where the game is still being won or lost), plus a share of the rest
            if visits and (abs(v) < search_below or rng.random() < search_frac):
                s = search_eval(k, b, int(p))
                if s is not None:
                    pol, v = s; did = True
            pis.append(pol.T if p == BLUE else pol); vs.append(v); ok.append(True); searched.append(did)
            if wid == 0 and (j + 1) % 2000 == 0:
                el = time.perf_counter() - t0
                print(f"  worker 0: {j + 1}/{len(boards)} positions ({sum(searched)} searched), "
                      f"{(j + 1) / el:.0f}/s per process", flush=True)
    finally:
        k.close()
    return (wid, np.array(pis, np.float32).reshape(-1, N * N), np.array(vs, np.float32), np.array(ok, bool),
            np.array(searched, bool))


def label(out, paths, procs, limit, seed, early_stones=0, late_frac=1.0, visits=0, search_below=0.9,
          search_frac=0.0, shard=None):
    t0 = time.perf_counter()
    B, P, Z = load_positions(paths)
    if early_stones and late_frac < 1.0:
        # stratified: every early position (games are decided early), a random share of the later ones
        stones = (B != 0).reshape(len(B), -1).sum(1)
        keep = (stones <= early_stones) | (np.random.default_rng(seed + 1).random(len(B)) < late_frac)
        print(f"stratified: {int((stones <= early_stones).sum())} positions with <= {early_stones} stones (all kept), "
              f"{int((stones > early_stones).sum())} later ones ({late_frac:.0%} kept) -> {int(keep.sum())}", flush=True)
        B, P, Z = B[keep], P[keep], Z[keep]
    if limit:
        idx = np.random.default_rng(seed).permutation(len(B))[:limit]
        B, P, Z = B[idx], P[idx], Z[idx]
    if shard:                                      # (i, n): this job labels every n-th position starting at i
        i, n = shard
        B, P, Z = B[i::n], P[i::n], Z[i::n]
        print(f"shard {i}/{n}", flush=True)
    mode = (f"search {visits} visits where raw |v| < {search_below}" + (f" (+{search_frac:.0%} of the rest)" if
            search_frac else "") + ", raw net elsewhere") if visits else "raw net only"
    print(f"{len(B)} distinct positions from {len(paths)} buffer file(s) ({time.perf_counter() - t0:.0f}s); "
          f"labelling with {procs} KataHex processes, {mode}", flush=True)
    chunks = np.array_split(np.arange(len(B)), procs)
    t1 = time.perf_counter()
    with get_context("spawn").Pool(procs) as pool:
        parts = sorted(pool.imap_unordered(worker, [(i, B[c], P[c], visits, search_below, search_frac, seed * 1000 + i)
                                                    for i, c in enumerate(chunks)]), key=lambda q: q[0])
    PI = np.concatenate([p[1] for p in parts]); V = np.concatenate([p[2] for p in parts])
    OK = np.concatenate([p[3] for p in parts]); SR = np.concatenate([p[4] for p in parts])
    dt = time.perf_counter() - t1
    B, P, Z, PI, V, SR = B[OK], P[OK], Z[OK], PI[OK], V[OK], SR[OK]
    if visits:
        print(f"searched {SR.sum()} of {len(SR)} positions ({SR.mean():.0%})")
    boards = np.empty((2 * len(B), N, N), np.int8); boards[0::2], boards[1::2] = B, B[:, ::-1, ::-1]
    pis = np.empty((2 * len(B), N * N), np.float32)
    pis[0::2], pis[1::2] = PI, PI.reshape(-1, N, N)[:, ::-1, ::-1].reshape(-1, N * N)
    np.savez_compressed(out, boards=boards, players=np.repeat(P, 2), pis=pis.astype(np.float16),
                        vs=np.repeat(V, 2), zs=np.repeat(Z, 2), searched=np.repeat(SR, 2))
    ent = float(np.mean(-(PI * np.log(np.clip(PI, 1e-12, 1))).sum(1)))
    print(f"labelled {len(B)} positions ({(~OK).sum()} skipped) in {dt / 60:.1f} min = {len(B) / dt:.0f} positions/s "
          f"({len(B) / dt * 3600 / 1e6:.2f}M/h)")
    print(f"KataHex value: mean |v| {np.abs(V).mean():.2f}, share |v|>0.9 {np.mean(np.abs(V) > 0.9):.0%}, "
          f"sign agrees with our game result {np.mean(np.sign(V) == Z):.0%}; policy entropy {ent:.2f}, "
          f"top-move prob {PI.max(1).mean():.2f}")
    print(f"saved {out} ({len(boards)} rows incl. rotations)")


# ---------------------------------------------------------------- check mode
def check(paths, limit, seed):
    """Raw-policy layout and perspective vs KataHex's own search on real positions. The raw net's top move should
    usually be the search's top move; a wrong layout (transpose / flip) or wrong side to move would collapse this."""
    B, P, _ = load_positions(paths)
    idx = np.random.default_rng(seed).permutation(len(B))[:limit]
    k = Kata(); k.cmd(f"boardsize {N}"); k.cmd("kata-set-param maxVisits 400")
    transforms = {"as read": lambda a: a, "transposed": lambda a: a.T, "flip rows": lambda a: a[::-1],
                  "flip cols": lambda a: a[:, ::-1]}
    hits = {name: 0 for name in transforms}; vsign = n = 0
    try:
        for i in idx:
            b, p = B[i], int(P[i])
            r = raw_eval(k, b, p)
            if r is None:
                continue
            pol, v = r
            # raw_eval left the position set up with `p` to move: search it for that colour, then undo the move
            col = "b" if p == RED else "w"
            k.send(f"kata-genmove_analyze {col} 100000")
            info, chosen = "", None
            while True:
                line = k.readline()
                if line.startswith("info "):
                    info = line
                elif line.startswith("play "):
                    chosen = line.split()[1]; break
                elif line.startswith("?"):
                    raise RuntimeError(line)
            k.readline(); k.cmd("undo")
            best = from_vertex(chosen)
            seg = info.split("info ")[1].split()
            search_v = 2 * float(seg[seg.index("winrate") + 1]) - 1
            for name, f in transforms.items():
                t = f(pol)
                hits[name] += np.unravel_index(int(np.argmax(np.where(b == 0, t, -1))), (N, N)) == best
            vsign += np.sign(v) == np.sign(search_v); n += 1
    finally:
        k.close()
    print(f"{n} positions: raw-net top move == search's move, by layout:")
    for name in transforms:
        print(f"  {name:10s} {hits[name] / n:.0%}")
    print(f"raw value sign == search value sign (side to move): {vsign / n:.0%}")
    good = hits["as read"] == max(hits.values()) and hits["as read"] / n > 0.4 and vsign / n > 0.8
    print("CHECK PASSED" if good else "CHECK FAILED - do not use these labels")
    return good


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="--check: BUFFER...; otherwise OUT.npz BUFFER...")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="label at most this many positions (random sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--early-stones", type=int, default=0, help="with --late-frac: keep every position with at most "
                    "this many stones (e.g. 20)")
    ap.add_argument("--late-frac", type=float, default=1.0, help="share of later positions to keep (e.g. 0.35)")
    ap.add_argument("--visits", type=int, default=0, help="search positions with this many visits (0 = raw net only)")
    ap.add_argument("--search-below", type=float, default=0.9,
                    help="with --visits: search positions whose raw |value| is below this (undecided)")
    ap.add_argument("--search-frac", type=float, default=0.0,
                    help="with --visits: also search this share of the other (decided) positions")
    ap.add_argument("--shard", default=None, help="i/n: label only every n-th position starting at i (job arrays)")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check(a.files, a.limit or 60, a.seed) else 1)
    shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
    label(a.files[0], a.files[1:], a.procs, a.limit, a.seed, a.early_stones, a.late_frac, a.visits,
          a.search_below, a.search_frac, shard)
