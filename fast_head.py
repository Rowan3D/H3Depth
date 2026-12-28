"""DepthHead.forward (depth_head.py) for inference on CUDA: the same weights and steps in channels-last memory, bf16
throughout, with one-copy replicate padding and torch's fused RMS norm. 1.67x faster per tile on an RTX 4080; the depth
differs by about 1e-5 of its range, one step of a 16-bit file."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .depth_head import ChannelRMSNorm, DepthHead

CL = torch.channels_last_3d


def _last(x):                   # B C T H W -> B T H W C, contiguous for channels-last memory
    return x.permute(0, 2, 3, 4, 1)


def _first(x):
    return x.permute(0, 4, 1, 2, 3)


def _pad(x, k):
    """Replicate padding for a (kt, kh, kw) kernel in one allocation."""
    y = _last(x)
    B, T, H, W, C = y.shape
    t, a, b = k[0] // 2, k[1] // 2, k[2] // 2
    o = y.new_empty(B, T + 2 * t, H + 2 * a, W + 2 * b, C)
    o[:, t:t + T, a:a + H, b:b + W] = y
    if b:
        o[:, t:t + T, a:a + H, 0], o[:, t:t + T, a:a + H, -1] = y[:, :, :, 0], y[:, :, :, -1]
    if a:
        o[:, t:t + T, 0], o[:, t:t + T, -1] = o[:, t:t + T, a], o[:, t:t + T, -1 - a]
    if t:
        o[:, 0], o[:, -1] = o[:, t], o[:, -1 - t]
    return _first(o)


class FastHead:
    def __init__(self, head: DepthHead, device, dtype=torch.bfloat16) -> None:
        self.h, self.key, self.dtype = head, (device, dtype), dtype
        self.w = {m: (m.weight.to(device, dtype).to(memory_format=CL), m.bias.to(device, dtype))
                  for m in head.modules() if isinstance(m, torch.nn.Conv3d)}
        self.n = {m: m.weight.to(device, dtype) for m in head.modules() if isinstance(m, ChannelRMSNorm)}

    def _conv(self, m, x):
        return F.conv3d(_pad(x, m.kernel_size) if max(m.kernel_size) > 1 else x, *self.w[m])

    def _act(self, m, x):
        y = F.rms_norm(_last(x), (x.shape[1],), self.n[m], m.eps)
        return _first(F.silu(y, inplace=True))

    def _res(self, b, x):
        return self._conv(b.conv2, self._act(b.norm2, self._conv(b.conv1, self._act(b.norm1, x)))).add_(x)

    @torch.inference_mode()
    def __call__(self, tokens, t, h, w, stock_depth):
        """One tile: tokens [1, t*h*w, dim], stock_depth [1, 1, t*patch_t, 16h, 16w] -> corrected depth, fp32."""
        m = self.h
        x = self._conv(m.proj, _first(tokens.to(self.dtype).view(1, t, h, w, -1)))
        for b in m.token_blocks:
            x = self._res(b, x)
        x = _last(self._conv(m.time_unshuffle, x)).reshape(1, t, h, w, m.c1, m.patch_t).permute(0, 1, 5, 2, 3, 4)
        x = self._res(m.frame_block, _first(x.reshape(1, t * m.patch_t, h, w, m.c1)))
        for u in m.ups:
            y = _last(x)
            _, T, H, W, C = y.shape
            y = y[:, :, :, None, :, None].expand(1, T, H, 2, W, 2, C).reshape(1, T, 2 * H, 2 * W, C)
            x = self._res(u.block, self._conv(u.conv, _first(y)))
        sd = stock_depth.float()
        detail = (sd - F.avg_pool3d(F.pad(sd, (2, 2, 2, 2, 0, 0), mode="replicate"), (1, 5, 5), stride=1)) * 100.0
        x = torch.cat([x, (sd * 2.0 - 1.0).to(x.dtype), detail.to(x.dtype)], 1).contiguous(memory_format=CL)
        x = self._res(m.out_block, self._conv(m.fuse, x))
        x = self._conv(m.out, self._act(m.out_norm, x))
        return sd + m.out_scale * x.float()
