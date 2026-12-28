# Copied unchanged from the 2D-3D research converter (converter/).
"""Depth edge preparation for warping + inpainting (render time only; the stored depth is untouched).

Works on a NEAR-IS-LARGER map (inverse depth, 0 = sky / infinitely far), at full frame resolution.

Why: soft or out-of-focus object edges carry the object's colour a few pixels past the depth edge. If the depth
edge sits exactly on the object outline, that fringe stays behind with the background when the object shifts,
and the disocclusion gap is bordered by (and inpainted from) the object's colour - a ghost outline. Growing the
near side of every depth edge slightly over those pixels moves the fringe WITH the object, so the gap behind it
is bordered by clean background and the inpainting copies background colour.

  edge fix   at depth edges only: blur the map (3x3) and take the local maximum, blended in by an edge weight,
             nx / ny iterations. min(nx, ny) iterations use a 3x3 window, the rest 3x1 (vertical) or 1x3
             (horizontal) - x and y are separately adjustable. Turns hard, jagged or stair-stepped edges into a
             clean soft step that sits just outside the object (the idea of iw3's "edge dilation").
  outer      grow near objects at their edges by N px (max filter, applied only in a band around edges).
  inner      shrink them by N px (min filter), for sources whose edges are already too wide.
Counts are pixels at a 1920-wide frame and are scaled to the actual width (so a 4K or 960 px clip behaves alike).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

REF_WIDTH = 1920


def _blur3(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=x.device, dtype=x.dtype) / 16.0
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k.view(1, 1, 3, 3))


def _max(x: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
    return F.max_pool2d(F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2), mode="replicate"), (kh, kw), stride=1)


def _min(x: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
    return -_max(-x, kh, kw)


def edge_weight(x: torch.Tensor) -> torch.Tensor:
    """0..1 per pixel: how large the local 3x3 depth range is compared with the rest of the frame."""
    rng = _max(x, 3, 3) - _min(x, 3, 3)
    z = (rng - rng.mean()) / (rng.std() + 1e-6)
    z = z.clamp(-3, 3)
    return (z - z.amin()) / (z.amax() - z.amin() + 1e-6)


def _scaled(n: int, width: int) -> int:
    return 0 if n <= 0 else max(1, round(n * width / REF_WIDTH))


@torch.inference_mode()
def edge_fix(inv: torch.Tensor, nx: int = 2, ny: int = 2, outer: int = 0, inner: int = 0) -> torch.Tensor:
    """inv: (H,W) near-is-larger map (e.g. inverse depth). Returns the prepared map, same shape and dtype."""
    if not (nx or ny or outer or inner):
        return inv
    w_px = inv.shape[-1]
    nx, ny, outer, inner = (_scaled(v, w_px) for v in (nx, ny, outer, inner))
    x = inv[None, None].float()
    both = min(nx, ny)
    for kh, kw, n in ((3, 3, both), (3, 1, ny - both), (1, 3, nx - both)):
        for _ in range(n):
            wt = edge_weight(x)
            x = x * (1 - wt) + _max(_blur3(x), kh, kw) * wt
    if outer or inner:
        n = max(outer, inner)
        band = _max(edge_weight(x), 2 * n + 1, 2 * n + 1)      # cover the band that moves
        if outer:
            x = x * (1 - band) + _max(x, 2 * outer + 1, 2 * outer + 1) * band
        if inner:
            x = x * (1 - band) + _min(x, 2 * inner + 1, 2 * inner + 1) * band
    return x[0, 0].to(inv.dtype)
