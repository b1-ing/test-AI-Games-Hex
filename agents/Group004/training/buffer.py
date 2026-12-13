import os
import numpy as np
import torch
from agents.Group004.inference import encode

class ReplayBuffer:
    def __init__(self, capacity, n=11):
        self.capacity = capacity
        self.players = np.zeros(capacity, np.int8)
        self.boards = np.zeros((capacity, n, n), np.int8)
        self.pis = np.zeros((capacity, n * n), np.float16)
        self.zs = np.zeros(capacity, np.int8)
        self.next = 0
        self.size = 0


    def add(self, positions):
        for board, player, pi, z in positions:
            i = self.next
            self.boards[i], self.players[i], self.pis[i], self.zs[i] = board, player, pi, z
            self.next = (i + 1) % self.capacity  # wrap around: overwrite the oldest
            self.size = min(self.size + 1, self.capacity)


    def __len__(self):
        return self.size

    def sample_batch(self, batch_size, rng):
        # Sample uniformly across positions.
        if self.size == 0:
            raise ValueError("sample_batch called on an empty buffer")
        idx = rng.integers(0, self.size, size=batch_size)
        x = encode(self.boards[idx], self.players[idx])
        pis = self.pis[idx].astype(np.float32)
        zs = self.zs[idx].astype(np.float32)  #x, pis, zs, fed to nn
        return torch.from_numpy(x), torch.from_numpy(pis), torch.from_numpy(zs)


    def save(self, path):
        # buffer is gitignored, thus it only stays on csf3 (my login node, if you want the buffer ask me for it)
        tmp = path + ".tmp.npz"  # savez adds .npz if missing, so name it ourselves
        np.savez_compressed(tmp, boards=self.boards, players=self.players, pis=self.pis,
                            zs=self.zs, next=self.next, size=self.size)
        os.replace(tmp, path)

    def load(self, path):
        with np.load(path) as d:
            if d["boards"].shape != self.boards.shape:
                raise ValueError(f"Buffer file has shape {d['boards'].shape}, "
                                 f"expected {self.boards.shape} (capacity or board size changed?)")
            self.boards[:] = d["boards"]
            self.players[:] = d["players"]
            self.pis[:] = d["pis"]
            self.zs[:] = d["zs"]
            self.next = int(d["next"])
            self.size = int(d["size"])


