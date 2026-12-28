# Copied unchanged from the 2D-3D research converter (converter/).
"""Depth-image-based rendering of one eye: z-buffered depth splat + ONE backward colour sample.

The first prototype (stereo.warp_eye) splatted colour forward and averaged whatever landed on a pixel, which
leaves stripes and speckle on stretched surfaces and blends edges. Here:
  1. only the SHIFT map is splatted to the target view, each source pixel onto its two covering columns, with a
     z-buffer (scatter amax: the nearest surface wins; deterministic, unlike splat write order on CUDA);
  2. a target pixel keeps its splat only if the source pixel it then samples really has that shift
     (consistency), otherwise background splats next to an edge would sample the foreground;
  3. gaps: the nearest kept pixel on each side (one cummax / cummin scan, any width); a narrow gap inside a
     stretched surface is resampled with its neighbour's shift, a real hole takes the SOURCE position of its
     background (farther) neighbour, i.e. the background is stretched across the hole;
  4. the colour is sampled once, backwards, from the source (bicubic) - surfaces stay continuous.
Masks for the inpainting model: the holes, and the band where the warp STRETCHED the source (the source index
advances < 0.4 px per output px, runs of >= 3 px, grown 2 px), which looks smeared - the damage mask the owner's
inpaint model was trained on. Pixels that came from beyond the frame edge are not marked: there is nothing on
that side to fill from.

shift (B,1,H,W): how far this eye moves each pixel, px, POSITIVE = in front of the screen.
sign: +1 left eye (moves in-front content right), -1 right eye.
With parallax p = x_right - x_left (< 0 in front) and symmetric eyes: shift = -p / 2.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _nearest_valid(valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column index of the nearest valid pixel to the left / right of every pixel (-1 / W when none)."""
    w = valid.shape[-1]
    idx = torch.arange(w, device=valid.device).view(1, 1, 1, w).expand_as(valid)
    left = torch.cummax(torch.where(valid, idx, torch.full_like(idx, -1)), dim=-1).values
    right = torch.flip(torch.cummin(torch.flip(torch.where(valid, idx, torch.full_like(idx, w)), (-1,)), dim=-1).values,
                       (-1,))
    return left, right


def stretch_mask(src_x: torch.Tensor, max_grad: float = 0.4, min_run: int = 3, grow: int = 2) -> torch.Tensor:
    """Where the source index advances < max_grad px per output px: the stretched (smeared-looking) band."""
    g = src_x[..., 1:] - src_x[..., :-1]
    st = g < max_grad
    m = F.pad(st, (1, 0), value=False) | F.pad(st, (0, 1), value=False)
    m &= ~F.pad(g < -1.0, (1, 0), value=False)                # a jump back is an occlusion, not a stretch
    if min_run > 1:                                           # drop runs narrower than min_run
        k = min_run | 1
        eroded = -F.max_pool2d(-m.float(), (1, k), 1, (0, k // 2))
        m = (F.max_pool2d(eroded, (1, k), 1, (0, k // 2)) > 0) & m
    if grow > 0:
        m = F.max_pool2d(m.float(), (1, 2 * grow + 1), 1, (0, grow)) > 0
    return m


@torch.inference_mode()
def warp_eye(rgb: torch.Tensor, shift: torch.Tensor, sign: int, resample: str = "bicubic", hole_px: int = 2):
    """rgb (B,3,H,W) 0..1, shift (B,1,H,W) px. -> view (B,3,H,W), hole (B,1,H,W) bool, stretch (B,1,H,W) bool."""
    b, _, h, w = rgb.shape
    pad = int(math.ceil(float(shift.abs().amax()))) + 2
    rgb_p = F.pad(rgb, (pad, pad, 0, 0), mode="replicate")
    s_p = F.pad(shift.float(), (pad, pad, 0, 0), mode="replicate")
    wp = w + 2 * pad
    consistency = 0.05 * float(s_p.amax() - s_p.amin()) + 0.25
    x = torch.arange(wp, device=rgb.device, dtype=torch.float32).view(1, 1, 1, wp)
    u = x + sign * s_p                                          # where each source pixel lands

    none = -1e6
    tgt = torch.full((b, 1, h, wp), none, device=rgb.device)
    t0 = u.floor().long().clamp(0, wp - 1)
    tgt.scatter_reduce_(-1, t0, s_p, reduce="amax", include_self=True)
    tgt.scatter_reduce_(-1, (t0 + 1).clamp(0, wp - 1), s_p, reduce="amax", include_self=True)
    valid = tgt > none / 2
    src_x = x - sign * tgt
    xs = src_x.round().long().clamp(0, wp - 1)
    valid &= (torch.gather(s_p, -1, xs) - tgt).abs() <= consistency

    left, right = _nearest_valid(valid)
    run = (right - left - 1).clamp(min=0)
    hole = (~valid) & (run >= hole_px)
    lc, rc = left.clamp(0, wp - 1), right.clamp(0, wp - 1)
    sl, sr = torch.gather(tgt, -1, lc), torch.gather(tgt, -1, rc)
    use_l = (left >= 0) & ((right >= wp) | (sl <= sr))          # the farther (smaller shift) neighbour
    s_fill = torch.where(use_l, sl, sr)
    src_small = x - sign * s_fill
    src_nb = torch.where(use_l, torch.gather(src_x, -1, lc), torch.gather(src_x, -1, rc))
    ok_small = (torch.gather(s_p, -1, src_small.round().long().clamp(0, wp - 1)) - s_fill).abs() <= consistency
    src_x = torch.where(valid, src_x, torch.where(hole | ~ok_small, src_nb, src_small))

    gx = src_x / (wp - 1) * 2 - 1
    gy = (torch.arange(h, device=rgb.device, dtype=torch.float32) / max(h - 1, 1) * 2 - 1).view(1, 1, h, 1)
    grid = torch.stack([gx.expand(b, 1, h, wp)[:, 0], gy.expand(b, 1, h, wp)[:, 0]], dim=-1)
    view = F.grid_sample(rgb_p, grid, mode=resample, padding_mode="border", align_corners=True).clamp(0, 1)
    keep = slice(pad, pad + w)
    inside = (src_x >= pad - 0.5) & (src_x <= pad + w - 0.5)
    return view[..., keep], (hole & inside)[..., keep], (stretch_mask(src_x) & inside)[..., keep]


@torch.inference_mode()
def render_pair(rgb: torch.Tensor, parallax: torch.Tensor, resample: str = "bicubic"):
    """rgb (1,3,H,W) 0..1, parallax (H,W) px (x_right - x_left). Both eyes symmetric.
    -> (left, right) views (1,3,H,W) and their damage masks (holes | stretched band) (1,1,H,W) bool,
       plus the true-hole masks (for statistics)."""
    shift = (-0.5 * parallax)[None, None]
    left, hl, stl = warp_eye(rgb, shift, +1, resample)
    right, hr, str_ = warp_eye(rgb, shift, -1, resample)
    return left, right, hl | stl, hr | str_, hl, hr
