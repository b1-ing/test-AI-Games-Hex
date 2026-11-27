import os

import numpy as np
import torch

from agents.Group004.inference import encode

class ReplayBuffer:
    def __init__(self, capacity, n=11):
        self.capacity = capacity
        self.boards = np.zeros((capacity, n, n), np.int8)
        self.pis = np.zeros((capacity, n, n), np.float16)
        self.zs = np.zeros(capacity, np.int8)
        self.players = np.zeros(capacity, np.int8)
        self.next = 0
        self.size = 0


    def add(self, positions):
        for board, player, pi, z in positions:  # selfplay yields 4-tuples
            i = self.next
            self.boards[i], self.players[i], self.zs[i] = board, player, z
            self.pis[i] = np.reshape(pi, self.pis.shape[1:])  # selfplay pi is flat n*n
            self.next = (i + 1) % self.capacity  # wrap around: overwrite the oldest
            self.size = min(self.size + 1, self.capacity)


    def __len__(self):
        return self.size

    def _tensors(self, idx):
        """(x, target_pi, target_z) training tensors for the positions at `idx`."""
        # same encode() the net sees while playing; pis are already stored in that frame
        x = encode(self.boards[idx], self.players[idx])
        return (torch.from_numpy(x),
                torch.from_numpy(self.pis[idx].reshape(len(x), -1).astype(np.float32)),  # (M, n*n) like the logits
                torch.from_numpy(self.zs[idx].astype(np.float32)))

    def sample_all(self):
        """Returns (x, target_pi, target_z) for every stored position (tests, small buffers)."""
        return self._tensors(np.arange(self.size))

    # Per-round sampling: coach trains on a random sample sized to the NEW data each round,
    # not the whole buffer, so training time stays flat as the buffer fills, old positions
    # aren't retrained dozens of times, and only the sample is encoded (not ~1 GB at 11x11).
    def sample(self, k, rng):
        """k distinct random positions (all of them if k >= len), as (x, target_pi, target_z)."""
        k = min(k, self.size)
        return self._tensors(rng.choice(self.size, size=k, replace=False))


    def save(self, path):
        """Write to a temp file, then rename: a job killed mid-save leaves the old file intact."""
        tmp = path + ".tmp.npz"  # savez adds .npz if missing, so name it ourselves
        np.savez_compressed(tmp, boards=self.boards, players=self.players, pis=self.pis,
                            zs=self.zs, next=self.next, size=self.size)
        os.replace(tmp, path)

    def load(self, path):
        with np.load(path) as d:  # plain numeric arrays: no allow_pickle needed
            if d["boards"].shape != self.boards.shape:
                raise ValueError(f"Buffer file has shape {d['boards'].shape}, "
                                 f"expected {self.boards.shape} (capacity or board size changed?)")
            self.boards[:] = d["boards"]
            self.players[:] = d["players"]
            self.pis[:] = d["pis"]
            self.zs[:] = d["zs"]
            self.next = int(d["next"])
            self.size = int(d["size"])


