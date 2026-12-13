"""Seed a deeper network from an existing run so coach.py can --resume it.

    python grow_net.py --src 11x11_main --dst 11x11_big --blocks 10

Copies every old weight; the extra residual blocks start as exact identities
(bn2 weight/bias = 0), so the new net plays exactly like the old one at first.
Also copies buffer.npz and writes state.json so coach resumes from the same round.
"""
import argparse, json, shutil
from pathlib import Path
import torch, torch.nn as nn
from agents.Group004.net import HexNet

p = argparse.ArgumentParser()
p.add_argument("--src", default="11x11_main")
p.add_argument("--dst", default="11x11_big")
p.add_argument("--blocks", type=int, default=10)
a = p.parse_args()

src, dst = Path("runs") / a.src, Path("runs") / a.dst
if (dst / "state.json").exists():
    raise SystemExit(f"{dst} already has a run; refusing to overwrite")
state = json.loads((src / "state.json").read_text())
rnd = state["round"]
old = torch.load(src / f"round_{rnd:04d}.pt", map_location="cpu", weights_only=False)
cfg = dict(old["config"]); assert a.blocks > cfg["blocks"]
cfg["blocks"] = a.blocks

big = HexNet(**cfg)
missing, unexpected = big.load_state_dict(old["net"], strict=False)
assert not unexpected and all(k.startswith("body.") for k in missing), (missing, unexpected)
for blk in big.body[old["config"]["blocks"]:]:
    nn.init.zeros_(blk.bn2.weight); nn.init.zeros_(blk.bn2.bias)

# sanity check: identical outputs to the old net
small = HexNet(**old["config"]); small.load_state_dict(old["net"])
small.eval(); big.eval()
x = (torch.rand(64, 3, cfg["n"], cfg["n"]) > 0.6).float()
with torch.no_grad():
    (l1, v1), (l2, v2) = small(x), big(x)
assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5), "grown net differs!"

dst.mkdir(parents=True, exist_ok=True)
torch.save({"net": big.state_dict(), "config": cfg}, dst / f"round_{rnd:04d}.pt")   # no "opt": fresh optimizer
shutil.copy2(src / "buffer.npz", dst / "buffer.npz")
(dst / "state.json").write_text(json.dumps(state))
print(f"seeded {dst} at round {rnd}: {cfg}, outputs match the old net")
