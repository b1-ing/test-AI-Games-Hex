"""Faster copies of HexNet for SELF-PLAY ONLY (never for the net being trained).

Batched GPU self-play spends most of its GPU time on overhead, not maths: the net is
tiny, so each forward pass is ~40 small GPU kernels launched one by one. Measured on an
RTX 4050 at batch 16: 2.6 ms per call plain, 0.65 ms with the tricks below.

  1. BatchNorm folding: in eval mode each BatchNorm is a fixed per-channel scale + shift,
     which can be folded into the preceding convolution's weights. Same outputs, fewer
     kernels (also ~26% faster on CPU at batch 1).
  2. CUDA graphs (GPU only): record the whole forward pass once per batch size, then
     replay it as a single launch. Graphs need fixed shapes, so batches are padded up to
     the next bucket size (1, 2, 4, ... max_batch) and the extra rows are discarded.

inference.predict_arrays only needs .n, .parameters(), .eval() and net(x) -> (logits, values),
so the wrapper below can be passed anywhere a HexNet is.
Weights change every round: build a new fast net from the updated HexNet each round
(folding + graph capture take well under a second).
"""
import copy

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fold_batchnorm(net):
    """A copy of `net` (a HexNet) with every BatchNorm folded into its convolution.

    Relies on HexNet's layout: stem / p_conv / v_conv = Sequential(conv, bn, relu), and each
    residual block has conv1/bn1 and conv2/bn2. If net.py changes, this raises rather than
    silently producing a different net (and tests/test_training.py checks the outputs match).
    """
    f = copy.deepcopy(net).eval()
    for blk in f.body:
        blk.conv1 = fuse_conv_bn_eval(blk.conv1, blk.bn1)
        blk.bn1 = nn.Identity()
        blk.conv2 = fuse_conv_bn_eval(blk.conv2, blk.bn2)
        blk.bn2 = nn.Identity()
    for seq in (f.stem, f.p_conv, f.v_conv):
        if not (isinstance(seq[0], nn.Conv2d) and isinstance(seq[1], nn.BatchNorm2d)):
            raise TypeError("fold_batchnorm: unexpected HexNet layout; update fastnet.py")
        seq[0] = fuse_conv_bn_eval(seq[0], seq[1])
        seq[1] = nn.Identity()
    return f


class CudaGraphNet(nn.Module):
    """A folded HexNet on the GPU whose forward pass replays a recorded CUDA graph.

    One graph per bucket size, recorded the first time a batch of that size is seen.
    Batches larger than max_batch fall back to the normal forward pass.
    """

    def __init__(self, net, max_batch=64):
        super().__init__()
        self.inner = fold_batchnorm(net).cuda().eval()
        self.n = net.n
        self.max_batch = max_batch
        self._graphs = {}          # bucket size -> (graph, static input, static outputs)

    def _bucket(self, b):
        size = 1
        while size < b:
            size *= 2
        return size

    def _record(self, size):
        n = self.n
        static_x = torch.zeros(size, 3, n, n, device="cuda")
        side = torch.cuda.Stream()                 # warm-up must run on a side stream
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                self.inner(static_x)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            static_out = self.inner(static_x)
        self._graphs[size] = (graph, static_x, static_out)

    @torch.no_grad()
    def forward(self, x):
        b = x.shape[0]
        if b > self.max_batch:
            return self.inner(x)
        size = self._bucket(b)
        if size not in self._graphs:
            self._record(size)
        graph, static_x, (static_logits, static_values) = self._graphs[size]
        static_x[:b].copy_(x)
        if b < size:
            static_x[b:].zero_()                   # padding rows; their outputs are dropped
        graph.replay()
        # clone: the static outputs are overwritten by the next replay
        return static_logits[:b].clone(), static_values[:b].clone()


def fast_selfplay_net(net, device):
    """The net self-play workers should use: folded on CPU, folded + CUDA graphs on GPU."""
    if device == "cuda":
        return CudaGraphNet(net)
    return fold_batchnorm(net)
