"""Train a NEW network from scratch on KataHex-labelled positions (tools/katahex/kata_label.py output).

    python -m agents.Group004.training.kata_student --labels runs/kata_labels/*.npz \
        --extra "runs/katahex/kata_2641*.npz" --extra-frac 0.25 --dst 12x96 --blocks 12 --channels 96

Targets
  policy  KataHex's raw-net policy (already in our encoded frame).
  value   (1 - kata_v) * z + kata_v * KataHex value. KataHex calls ~98% of our positions decided, so its value adds
          little over the game result z and copying it alone made the net overconfident before; default kata_v 0.3.
Sampling
  Early positions (<= --early-stones stones) are drawn --early-weight times as often: that is where games are decided.
  --extra-frac of each batch comes from KataHex's own self-play files (--extra), which are stronger and more balanced
  but not positions our net reaches, so keep it a minority.
Output (same as copy_net.py) runs/<dst>/round_XXXX.pt + buffer.npz copy + state.json, so
  coach --config <dst> --resume  continues with self-play, and the .pt also loads in the agent.
Every --eval-every steps, on held-out labelled positions: top-1 agreement with KataHex, KL, value MSE vs game results.
With --ref (e.g. our current best checkpoint) the same numbers are printed for it once, as the bar to beat.
"""
import argparse, glob, json, math, shutil, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from agents.Group004.inference import encode
from agents.Group004.net import HexNet

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--labels", nargs="+", required=True, help="kata_label.py outputs (globs ok), e.g. one per shard")
p.add_argument("--extra", nargs="*", default=[], help="KataHex self-play .npz files (globs ok)")
p.add_argument("--extra-frac", type=float, default=0.25)
p.add_argument("--buffer", default="runs/11x11_exp/buffer.npz", help="copied to runs/<dst>/ for coach --resume")
p.add_argument("--buffer-frac", type=float, default=0.0,
               help="share of each batch from --buffer with its own self-play targets (pi, z): keeps what self-play "
                    "taught a fine-tuned net, e.g. 0.3 with --init")
p.add_argument("--init", default=None, help="fine-tune this checkpoint instead of training from scratch "
               "(its size overrides --blocks/--channels); use a lower --lr, e.g. 3e-4")
p.add_argument("--dst", required=True)
p.add_argument("--blocks", type=int, default=12)
p.add_argument("--channels", type=int, default=96)
p.add_argument("--head", default="fc", choices=["fc", "conv"], help="network heads (see net.py)")
p.add_argument("--round", type=int, default=0, help="round number to save as (coach resumes at round+1)")
p.add_argument("--steps", type=int, default=60000)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=2e-3, help="peak lr; 1k-step warm-up, cosine to lr/100")
p.add_argument("--weight-decay", type=float, default=1e-4)
p.add_argument("--kata-v", type=float, default=0.3, help="weight of KataHex's value in the value target")
p.add_argument("--early-stones", type=int, default=20)
p.add_argument("--early-weight", type=float, default=2.0)
p.add_argument("--holdout", type=int, default=20000)
p.add_argument("--eval-every", type=int, default=2000)
p.add_argument("--ref", default=None, help="checkpoint to score on the held-out set for comparison")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--force", action="store_true")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda" and torch.cuda.is_bf16_supported()))
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
N = 11

dst = Path("runs") / a.dst
if (dst / "state.json").exists() and not a.force:
    raise SystemExit(f"{dst} already has a run (state.json); refusing to overwrite (use --force)")


def load(patterns):
    files = sorted(f for pat in patterns for f in glob.glob(pat))
    if not files:
        return None, []
    parts = []
    for f in files:
        with np.load(f) as d:
            parts.append({k: d[k] for k in ("boards", "players", "pis", "vs", "zs")})
    cat = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    cat["pis"] = cat["pis"].astype(np.float16)            # keep memory down; cast per batch
    cat["vs"] = cat["vs"].astype(np.float32); cat["zs"] = cat["zs"].astype(np.float32)
    return cat, files


lab, lab_files = load(a.labels)
if lab is None:
    raise SystemExit("no label files found")
ext, ext_files = load(a.extra)
if ext is None:
    a.extra_frac = 0.0
buf = None
if a.buffer_frac > 0:
    with np.load(a.buffer) as d:
        size = int(d["size"]) if "size" in d else len(d["boards"])
        buf = {"boards": d["boards"][:size], "players": d["players"][:size], "pis": d["pis"][:size].astype(np.float16),
               "zs": d["zs"][:size].astype(np.float32)}
    buf["vs"] = buf["zs"]                                # self-play value target is the game result

# hold out whole rotation pairs (rows 2i, 2i+1) so the held-out set is truly unseen
pairs = rng.permutation(len(lab["boards"]) // 2)
nh = min(a.holdout // 2, len(pairs) // 10)
hold = np.sort(np.concatenate([2 * pairs[:nh], 2 * pairs[:nh] + 1]))
train = np.sort(np.concatenate([2 * pairs[nh:], 2 * pairs[nh:] + 1]))
stones = (lab["boards"][train] != 0).reshape(len(train), -1).sum(1)
w = np.where(stones <= a.early_stones, a.early_weight, 1.0)
w /= w.sum()
print(f"labels: {len(lab['boards'])} rows from {len(lab_files)} file(s): {len(train)} train / {len(hold)} held out; "
      f"{(stones <= a.early_stones).mean():.0%} early (x{a.early_weight}); "
      f"extra: {0 if ext is None else len(ext['boards'])} rows from {len(ext_files)} file(s) at {a.extra_frac:.0%}",
      flush=True)

cfg = dict(n=N, channels=a.channels, blocks=a.blocks)
if a.head != "fc":
    cfg["head"] = a.head
init = None
if a.init:
    init = torch.load(a.init, map_location="cpu", weights_only=False)
    cfg = dict(init["config"])
net = HexNet(**cfg).to(dev)
if init is not None:
    net.load_state_dict(init["net"])
    print(f"fine-tuning {a.init}", flush=True)
print(f"student {cfg} ({sum(t.numel() for t in net.parameters()) / 1e6:.2f}M params) on {dev}"
      f"{', bf16' if amp['enabled'] else ''}", flush=True)


def batch(src, idx):
    x = torch.from_numpy(encode(src["boards"][idx], src["players"][idx])).to(dev)
    legal = (x[:, 0] + x[:, 1] == 0).flatten(1)
    pi = torch.from_numpy(src["pis"][idx].astype(np.float32)).to(dev)
    v = torch.from_numpy((1 - a.kata_v) * src["zs"][idx] + a.kata_v * src["vs"][idx]).to(dev)
    z = torch.from_numpy(src["zs"][idx]).to(dev)
    return x, legal, pi, v, z


@torch.no_grad()
def evaluate(model):
    model.eval()
    agree = kl = vz = 0.0
    for s in range(0, len(hold), 2048):
        x, legal, pi, _, z = batch(lab, hold[s:s + 2048])
        with torch.autocast(**amp):
            logits, v = model(x)
        logp = F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), 1)
        agree += (logp.argmax(1) == pi.argmax(1)).float().sum().item()
        kl += (pi * (torch.log(pi.clamp_min(1e-12)) - logp.clamp_min(-1e4))).sum(1).sum().item()
        vz += F.mse_loss(v.float().view(-1), z, reduction="sum").item()
    model.train()
    m = len(hold)
    return agree / m, kl / m, vz / m


ag0 = evaluate(net) if init is not None else None
if ag0:
    print(f"start: top-1 agree with KataHex {ag0[0]:.1%}, KL {ag0[1]:.3f}, value MSE vs results {ag0[2]:.4f}", flush=True)
if a.ref:
    ck = torch.load(a.ref, map_location="cpu", weights_only=False)
    ref = HexNet(**ck["config"]); ref.load_state_dict(ck["net"]); ref.to(dev)
    ag, kl, vz = evaluate(ref)
    print(f"reference {a.ref}: top-1 agree with KataHex {ag:.1%}, KL {kl:.3f}, value MSE vs results {vz:.4f}", flush=True)
    del ref

opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
warm = min(1000, a.steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
n_ext = int(round(a.batch * a.extra_frac))
n_buf = int(round(a.batch * a.buffer_frac)) if buf is not None else 0
net.train()
t0 = time.perf_counter()
for step in range(1, a.steps + 1):
    x, legal, pi, v_t, _ = batch(lab, train[rng.choice(len(train), a.batch - n_ext - n_buf, p=w)])
    if n_buf:
        xb, lb, pb, _, zb = batch(buf, rng.integers(0, len(buf["boards"]), n_buf))
        x, pi, v_t = torch.cat([x, xb]), torch.cat([pi, pb]), torch.cat([v_t, zb])
    if n_ext:
        xe, le, pe, ve, _ = batch(ext, rng.integers(0, len(ext["boards"]), n_ext))
        x, pi, v_t = torch.cat([x, xe]), torch.cat([pi, pe]), torch.cat([v_t, ve])
    with torch.autocast(**amp):
        logits, v = net(x)
    p_loss = -(pi * F.log_softmax(logits.float(), 1)).sum(1).mean()   # unmasked, as in trainer.py
    v_loss = F.mse_loss(v.float().view(-1), v_t)
    opt.zero_grad(set_to_none=True)
    (p_loss + v_loss).backward()
    opt.step(); sched.step()
    if step % a.eval_every == 0 or step == a.steps:
        ag, kl, vz = evaluate(net)
        print(f"step {step:6d}  train p {p_loss.item():.3f} v {v_loss.item():.4f} | held-out: top-1 agree {ag:.1%}, "
              f"KL {kl:.3f}, value MSE vs results {vz:.4f} | lr {sched.get_last_lr()[0]:.1e}, "
              f"{time.perf_counter() - t0:.0f}s", flush=True)

dst.mkdir(parents=True, exist_ok=True)
torch.save({"net": net.state_dict(), "config": cfg}, dst / f"round_{a.round:04d}.pt")
if Path(a.buffer).exists():
    shutil.copy2(a.buffer, dst / "buffer.npz")
(dst / "state.json").write_text(json.dumps({"round": a.round}))
print(f"saved {dst}/round_{a.round:04d}.pt (+ buffer.npz, state.json): arena it, then "
      f"coach --config {a.dst} --resume continues at round {a.round + 1}", flush=True)
