"""Convolutional depth head for the H3 ViT video decoder (RESEARCH_dec4.md). Plain torch, shared by the musubi trainer
(scripts/train_depth_head.py) and the ComfyUI node (H3 Depth Decode), so both run the identical module.

The stock decoder's proj_out paints every latent token as its own 16x16x4 patch; no pixel ever sees a neighbouring
token, which is the 16 px grid. This head reads the same final tokens (after norm_out), mixes neighbours with convs at
token resolution, then upsamples by resize-convolution, and adds a correction to the stock patch depth:

    depth = stock_depth + head(tokens, stock_depth)          (last conv zero-initialised: step 0 == stock)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

PIX_MEAN = (0.485, 0.456, 0.406)
PIX_STD = (0.229, 0.224, 0.225)


class ChannelRMSNorm(nn.Module):
    """RMS over channels at each position (Wan's VAE norm): no statistics over space, so a tile is normalised the same
    whatever else is in it."""

    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + self.eps)
        # in the activations' dtype: an fp32 weight would promote every bf16 full-resolution activation to fp32
        return x * self.weight.to(x.dtype).view(1, -1, *([1] * (x.ndim - 2)))


def conv(cin: int, cout: int, k: tuple[int, int, int]) -> nn.Conv3d:
    return nn.Conv3d(cin, cout, k, padding=tuple(s // 2 for s in k), padding_mode="replicate")


class ResBlock(nn.Module):
    def __init__(self, c: int, k: tuple[int, int, int] = (3, 3, 3)) -> None:
        super().__init__()
        self.norm1, self.conv1 = ChannelRMSNorm(c), conv(c, c, k)
        self.norm2, self.conv2 = ChannelRMSNorm(c), conv(c, c, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(h)))


class Up(nn.Module):
    """Nearest x2 in space, then a 3x3 conv (resize-convolution: no uneven-overlap checkerboard), then a ResBlock that
    also mixes 3 frames."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = conv(cin, cout, (1, 3, 3))
        self.block = ResBlock(cout, (3, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.block(self.conv(x))


class DepthHead(nn.Module):
    def __init__(self, dim: int = 2048, c0: int = 384, c1: int = 192, widths: tuple[int, ...] = (128, 64, 48, 32),
                 patch_t: int = 4) -> None:
        super().__init__()
        # the full-resolution end is narrow: a 256 px tile of 28 frames is 1.8M pixels, so 64-48 channels there ran a
        # batch of 2 out of VRAM; the smoothing happens at token resolution (VGGT-Omega), the late stages carry detail
        self.config = {"dim": dim, "c0": c0, "c1": c1, "widths": ",".join(map(str, widths)), "patch_t": patch_t}
        self.patch_t, self.c1 = patch_t, c1
        self.proj = nn.Conv3d(dim, c0, 1)
        self.token_blocks = nn.Sequential(ResBlock(c0), ResBlock(c0))  # VGGT-style shallow convs at token resolution
        self.time_unshuffle = nn.Conv3d(c0, c1 * patch_t, 1)  # one latent -> its 4 frames
        self.frame_block = ResBlock(c1)  # blends the 4-frame latent groups
        ups, c = [], c1
        for w in widths:  # 1/16 -> 1/8 -> 1/4 -> 1/2 -> 1
            ups.append(Up(c, w))
            c = w
        self.ups = nn.ModuleList(ups)
        # + the stock depth, coarse and as fine detail (its 1-4 px structure, scaled up): the head sees exactly the seams
        # it must cancel. The detail is taken in fp32 before any cast: bf16 rounds depth near 1.0 to ~0.004, four times
        # the ~0.001 seams, which left the first v4 run blind to them (runs/dec4/failed_bf16_input)
        self.fuse = conv(c + 2, c, (1, 3, 3))
        self.out_block = ResBlock(c, (3, 3, 3))
        self.out_norm = ChannelRMSNorm(c)
        self.out = conv(c, 1, (1, 3, 3))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # the correction is ~1e-3 depth units: the conv works at ~0.1 and is scaled down, which keeps its numbers in
        # bf16's good range and gives Adam's ~lr-sized steps a sensible effect
        self.out_scale = 0.01
        self.checkpoint = False  # training: recompute the full-resolution stages in backward instead of storing them

    def forward(self, tokens: torch.Tensor, t: int, h: int, w: int, stock_depth: torch.Tensor) -> torch.Tensor:
        """tokens: [B, t*h*w, dim] after norm_out; stock_depth: [B, 1, t*patch_t, 16h, 16w] in [0, 1] depth units.
        Returns the corrected depth, same shape as stock_depth."""
        b = tokens.shape[0]
        x = tokens.transpose(1, 2).reshape(b, -1, t, h, w)
        x = self.token_blocks(self.proj(x))
        x = self.time_unshuffle(x).view(b, self.c1, self.patch_t, t, h, w).permute(0, 1, 3, 2, 4, 5)
        x = self.frame_block(x.reshape(b, self.c1, t * self.patch_t, h, w))
        for up in self.ups:
            x = torch.utils.checkpoint.checkpoint(up, x, use_reentrant=False) if self.checkpoint else up(x)
        sd = stock_depth.float()
        detail = (sd - F.avg_pool3d(F.pad(sd, (2, 2, 2, 2, 0, 0), mode="replicate"), (1, 5, 5), stride=1)) * 100.0
        x = self.fuse(torch.cat([x, (sd * 2.0 - 1.0).to(x.dtype), detail.to(x.dtype)], 1))
        x = torch.utils.checkpoint.checkpoint(self.out_block, x, use_reentrant=False) if self.checkpoint else self.out_block(x)
        x = self.out(F.silu(self.out_norm(x)))
        return sd + self.out_scale * x.float()


def stock_to_depth(pixels: torch.Tensor) -> torch.Tensor:
    """Decoder output in normalised pixel space [B, 3, F, H, W] -> grey depth [B, 1, F, H, W] in [0, 1] units."""
    mean = pixels.new_tensor(PIX_MEAN).view(1, 3, 1, 1, 1)
    std = pixels.new_tensor(PIX_STD).view(1, 3, 1, 1, 1)
    return (pixels * std + mean).mean(1, keepdim=True)


def depth_to_pixels(depth: torch.Tensor) -> torch.Tensor:
    """Grey depth back into the decoder's normalised pixel space, so the VAE's own tiling, blending and finalising
    run unchanged downstream."""
    mean = depth.new_tensor(PIX_MEAN).view(1, 3, 1, 1, 1)
    std = depth.new_tensor(PIX_STD).view(1, 3, 1, 1, 1)
    return (depth - mean) / std


def run_head(head: DepthHead, tokens: torch.Tensor, stock_pixels: torch.Tensor, t: int, h: int, w: int,
             dtype: torch.dtype | None = None) -> torch.Tensor:
    """Stock patch pixels + tokens -> corrected pixels in the decoder's output space, as fp32 (the corrections are
    near fp16's resolution; both the VAE's tile blending and finalising take fp32). The head runs in fp32, or under
    autocast to `dtype` (training uses bf16 to fit the full-resolution activations). Without gradients, a batch of
    tiles runs one tile at a time to keep the full-resolution activations of only one in VRAM."""
    with torch.autocast(device_type=tokens.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
        if torch.is_grad_enabled() or tokens.shape[0] == 1:
            depth = head(tokens.float(), t, h, w, stock_to_depth(stock_pixels.float()))
        else:
            depth = torch.cat([head(tk.float(), t, h, w, stock_to_depth(sp.float()))
                               for tk, sp in zip(tokens.split(1), stock_pixels.split(1))])
    return depth_to_pixels(depth)
