"""2x depth head (H3 depth tools): the depth at twice the processing size, from the depth and the source video at 2x.

Trained by scripts/head_2x.py (the project's PLAN_head2x.md) on exact 2x windows of D10's k=2 clips, with head C d10's
own predictions as input. File: models/depth_heads, metadata kind=head_2x, cfg {"width": w}. The net works on the
RGB + bilinear depth at 2x and on features + the 1x depth at 1x, with one temporal layer (3 frames) at 1x; its output is
a residual on the bilinear upsample, so it only adds detail on top of head C's values.

Upscaler2x streams it over a whole video: frames come in one at a time (in source order), go out in blocks of
`block`, with one frame of temporal context on each side - exactly what the 3-frame temporal layer sees.
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, k, s, k // 2)


class _Block(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.a, self.b = _conv(c, c), _conv(c, c)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(F.gelu(x))))


class Up2x(nn.Module):
    """(d1 [B, 1, F, h, w] in 0..1, rgb2 [B, 3, F, 2h, 2w] in 0..1) -> d2 [B, 1, F, 2h, 2w] (unclamped).
    Same layers and names as scripts/head_2x.py (the training code)."""
    kind = "head_2x"

    def __init__(self, width: int = 48) -> None:
        super().__init__()
        w = width
        self.stem = nn.Sequential(_conv(4, w), _Block(w))
        self.down = _conv(w, 2 * w, 3, 2)
        self.mid = nn.Sequential(_conv(2 * w + 1, 2 * w), _Block(2 * w), _Block(2 * w))
        self.temporal = nn.Conv3d(2 * w, 2 * w, (3, 1, 1), padding=(1, 0, 0))
        self.up = _conv(2 * w, 4 * w, 3)
        self.fuse = nn.Sequential(_conv(2 * w, w), _Block(w), _Block(w))
        self.out = _conv(w, 1)

    @staticmethod
    def _fold(x):
        b, c, f, h, w = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)

    @staticmethod
    def _unfold(x, b):
        bf, c, h, w = x.shape
        return x.reshape(b, bf // b, c, h, w).permute(0, 2, 1, 3, 4)

    def _temporal_res(self, m5):
        """m5 + temporal(m5), the (3,1,1) Conv3d done as 1x1 2D convs on the neighbour frames (same weights, same
        zero padding in time): 12-22, the Conv3d aborted inside cuDNN in ComfyUI on long videos."""
        wt, bias = self.temporal.weight, self.temporal.bias                 # [c, c, 3, 1, 1]
        xs = m5.unbind(2)
        out = []
        for t in range(len(xs)):
            y = F.conv2d(xs[t], wt[:, :, 1], bias)
            if t > 0:
                y = y + F.conv2d(xs[t - 1], wt[:, :, 0])
            if t + 1 < len(xs):
                y = y + F.conv2d(xs[t + 1], wt[:, :, 2])
            out.append(xs[t] + y)
        return torch.stack(out, 2)

    def forward(self, d1, rgb2, chunk: int = 1):
        """chunk: frames per pass through the 2x layers (their features are recomputed instead of kept: ~5 GB at a
        2048x1152 output otherwise)."""
        b = d1.shape[0]
        f1 = self._fold(d1)
        up = F.interpolate(f1, scale_factor=2, mode="bilinear", align_corners=False)
        x2 = torch.cat(((self._fold(rgb2) - 0.5) / 0.25, (up - 0.5) / 0.25), 1)
        n, step = x2.shape[0], max(1, chunk)
        m = torch.cat([self.mid(torch.cat((self.down(self.stem(x2[i:i + step])), (f1[i:i + step] - 0.5) / 0.25), 1))
                       for i in range(0, n, step)])
        m = self._fold(self._temporal_res(self._unfold(m, b)))
        res = []
        for i in range(0, n, step):
            u = F.pixel_shuffle(self.up(m[i:i + step]), 2)
            res.append(self.out(self.fuse(torch.cat((u, self.stem(x2[i:i + step])), 1))))
        return self._unfold(up + torch.cat(res), b)


def load_head_2x(path: str) -> Up2x:
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(path, "pt") as f:
        meta = f.metadata() or {}
    if meta.get("kind") != "head_2x":
        raise ValueError(f"{path} is not a 2x depth head (metadata kind={meta.get('kind')!r})")
    m = Up2x(**json.loads(meta.get("cfg", "{}")))
    m.load_state_dict(load_file(path))
    m.step = meta.get("step", "?")
    return m.eval().requires_grad_(False)


class Upscaler2x:
    """Streams a video's depth through Up2x. push(depth [h, w] float 0..1, rgb2 [2h, 2w, 3] uint8) per frame in source
    order; every finished 2x frame goes to sink([2h, 2w] float tensor on the CPU); finish() flushes the rest.
    block: new frames per GPU pass; each pass also carries one frame before and one after (temporal context), so the
    result does not depend on the block size."""

    def __init__(self, net: Up2x, sink, device, block: int = 8, chunk: int = 1):
        self.net, self.sink, self.dev = net, sink, device
        self.block, self.chunk = block, chunk
        self.d: list[torch.Tensor] = []
        self.rgb: list[np.ndarray] = []
        self.head = 0          # frames at the front of the lists that were already output (context only): 0 or 1
        self.dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32

    def push(self, depth: torch.Tensor, rgb2: np.ndarray) -> None:
        self.d.append(depth.float().cpu())
        self.rgb.append(rgb2)
        if len(self.d) >= self.head + self.block + 1:        # block new frames + one after them for context
            self._run(self.head, self.head + self.block)

    def finish(self) -> None:
        if len(self.d) > self.head:
            self._run(self.head, len(self.d))

    @torch.no_grad()
    def _run(self, a: int, b: int) -> None:
        """Run on all buffered frames, output frames a..b-1, keep frame b-1 (context) and anything after it."""
        net = self.net.to(self.dev)
        d1 = torch.stack(self.d)[None, None].to(self.dev, self.dtype)                       # [1, 1, F, h, w]
        rgb = torch.from_numpy(np.stack(self.rgb)).to(self.dev).permute(3, 0, 1, 2)[None]   # [1, 3, F, H, W] uint8
        rgb = rgb.to(self.dtype).div_(255.0)
        with torch.autocast(torch.device(self.dev).type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            out = net.to(dtype=self.dtype)(d1, rgb, chunk=self.chunk)[0, 0]
        out = out.float().cpu()
        for i in range(a, b):
            self.sink(out[i])
        self.d, self.rgb = self.d[b - 1:], self.rgb[b - 1:]
        self.head = 1
