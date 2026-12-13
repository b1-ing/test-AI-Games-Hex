"""Check a KataHex install before generating data: coordinates, colours, adjacency, and speed.

Usage: python selfcheck.py      (exit code 0 = all checks passed)
"""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kgtp import Kata
from kcoords import disp_to_vertex as V, to_vertex, from_vertex

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


k = Kata()
t = time.perf_counter(); k.cmd("boardsize 11"); k.cmd("kata-raw-nn 0")
print(f"engine up, first net eval after {time.perf_counter() - t:.1f}s (includes GPU init / tuning)", flush=True)

# 1. every cell can be named and lands where expected
bad = []
for r in range(11):
    for c in range(11):
        k.cmd("clear_board")
        if k.cmd(f"play b {to_vertex((r, c))}", check=False) is None or from_vertex(to_vertex((r, c))) != (r, c):
            bad.append((r, c))
check("all 121 cells addressable and round-trip", not bad, f"bad={bad[:5]}")


def white_win(black, white):
    k.cmd("clear_board")
    for b, w in zip(black, white):
        k.cmd(f"play b {V(*b)}"); k.cmd(f"play w {V(*w)}")
    return k.raw_nn()[0]


# 2. colours: both sides own a full vertical line -> the top-bottom player (black = our RED) has won
check("black connects top-bottom (our RED)", white_win([(5, r) for r in range(1, 12)], [(0, r) for r in range(1, 12)]) < 0.05)
check("white connects left-right (our BLUE)", white_win([(c, 6) for c in range(11)], [(c, 1) for c in range(11)]) > 0.95)
# 3. adjacency: display (+1,+1) diagonal is adjacent (staircase wins), (+1,-1) is not (white slips through)
check("display (+1,+1) diagonal adjacent",
      white_win([(c, c + 1) for c in range(11)], [(c, 7) for c in range(6)] + [(c, 6) for c in range(6, 11)]) < 0.05)
check("display (+1,-1) diagonal not adjacent",
      white_win([(c, 11 - c) for c in range(11)], [(c, 5) for c in range(6)] + [(c, 6) for c in range(6, 11)]) > 0.95)

# 4. speed
k.cmd("clear_board"); k.cmd(f"play b {V(5, 6)}")
t = time.perf_counter()
for _ in range(50):
    k.raw_nn()
print(f"raw net: {50 / (time.perf_counter() - t):.0f} evals/s (single process, batch 1)")
k.cmd("kata-set-param maxVisits 100")
t = time.perf_counter()
for i in range(6):
    k.cmd(f"genmove {'w' if i % 2 == 0 else 'b'}")
print(f"search @100 visits: {(time.perf_counter() - t) / 6:.2f}s/move")
k.close()
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED - do not generate data")
sys.exit(0 if ok else 1)
