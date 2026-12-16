import os
import time

import torch
import torch.nn.functional as F

from agents.Group004.net import HexNet


class Trainer:
    def __init__(self, n=11, channels=64, blocks=6, lr=1e-3, weight_decay=1e-4, device=None, head="fc"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = dict(n=n, channels=channels, blocks=blocks) #stores and loads the nn settings when pausing/resuming training
        if head != "fc":  # only stored when not the default, so older checkpoints' configs still match exactly
            self.config["head"] = head
        self.net = HexNet(**self.config).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)


    def train(self, buffer, steps, batch_size, rng):
        self.net.train()
        if len(buffer) == 0 or steps == 0: return {"p_loss": 0.0, "v_loss": 0.0, "secs": 0.0}
        t0 = time.perf_counter()
        p_sum = v_sum = 0.0
        for step in range(steps):
            board, pis, vs = buffer.sample_batch(batch_size, rng) #random sampling is now handled by sample_batch
            board = board.to(self.device)
            pis = pis.to(self.device)
            vs = vs.to(self.device).view(-1)

            logits, v = self.net(board)
            p_loss = -(pis * F.log_softmax(logits, dim=1)).sum(1).mean()
            v_loss = F.mse_loss(v, vs)
            loss = p_loss + v_loss

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            p_sum += p_loss.item()
            v_sum += v_loss.item()
        row = {"p_loss": p_sum / steps, "v_loss": v_sum / steps, "secs": time.perf_counter() - t0}
        print(f"train  policy {row['p_loss']:.4f}  value {row['v_loss']:.4f}  "
              f"({steps} steps, {row['secs']:.1f}s, buffer {len(buffer)})", flush=True)

        return row


    @torch.no_grad()
    def predict(self, x, mask):
        self.net.eval()
        x = x.to(self.device)
        mask = mask.to(self.device) #mask to check for legal moves
        logits, value = self.net(x)
        logits = logits.masked_fill(~mask, float("-inf"))
        return F.softmax(logits, dim=1).cpu(), value.cpu()

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, filename)
        torch.save({"net": self.net.state_dict(),
                    "opt": self.opt.state_dict(),
                    "config": self.config}, filepath)

    def export_weights(self, path):
        #without the optimiser info
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"net": self.net.state_dict(),
                    "config": self.config}, path)

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        filepath = os.path.join(folder, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model at {filepath}")
        checkpoint = torch.load(filepath, map_location=self.device)
        if checkpoint.get("config", self.config) != self.config:
            raise ValueError(f"Checkpoint is {checkpoint['config']}, "
                             f"this Trainer is {self.config}")
        self.net.load_state_dict(checkpoint["net"])
        if "opt" in checkpoint:
            self.opt.load_state_dict(checkpoint["opt"])



