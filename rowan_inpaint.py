# Copied from the 2D-3D research converter (converter/inpaint.py); only the vendored network import and the default path changed.
"""Inpainting of the warped eyes with the owner's trained video model (Inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth,
inpaint.nt_video_inpaint_v2_b), streaming per shot, both eyes.

The network (vendored, converter/vendor/nt_iw3) is used in three parts, as its own code is structured:
  prefix  stem .. the 1/8 blocks before the first temporal block: per frame, run ONCE when the frame arrives
  middle  the rest of the encoder with the temporal (time-only) gMLP blocks: needs a 12-frame window
  tail    decoder: per frame, only for the frames a window actually emits
Windows follow iw3's video inpainting (what the model was trained for): 12 frames = 3 context before, 6 kept,
3 after; stride 6; a shot starts with its first frame repeated as context and is flushed at its end, so no
window mixes two shots. The left eye is mirrored first, so both eyes look like right views to the model.

Per frame:
  mask       the warp's damage mask (holes | stretched band), iw3 mask_closing, optional outer / inner dilation
             (right-view based: outer grows into the background side)
  low-res    when the eye is larger than `max_side` (longest side), hole-aware downscale (valid pixels only,
             renormalised) and a max-pooled mask, so no thin band is lost; the fill is upscaled afterwards
Smoothing:
  seams      the 3 frames after a window's kept ones are decoded too and cross-faded (75/50/25 %) into the next
             window's prediction, so the fill doesn't jump every 6 frames
  temporal   the fill is blended with the previous frame's fill where the picture is still (motion gated)
  feather    the composite's soft mask is widened outward by N px (soft edge, no hard seam)
Composite: out = eye * (1 - w) + fill * w; outside w the warped pixels come back exactly.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


from .vendor.nt_iw3.models.video_inpaint_v2 import NTVideoInpaintV2B, _run_level, level_prefix

DEFAULT_MODEL = Path("")
SEAM = (0.75, 0.5, 0.25)        # share of the previous window's prediction in the first 3 frames of a window


def load_model(path: Path = DEFAULT_MODEL, device: str = "cuda") -> NTVideoInpaintV2B:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not str(ck.get("name", "")).startswith("inpaint.nt_video_inpaint_v2"):
        raise ValueError(f"{path}: not an nt_video_inpaint_v2 model ({ck.get('name')})")
    m = NTVideoInpaintV2B(**ck.get("kwargs", {}))
    m.load_state_dict(ck["state_dict"], strict=True)
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    return m.eval().to(device=device, dtype=dtype)


def _gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def soft_mask(m: torch.Tensor) -> torch.Tensor:
    """The model's own preprocessing: hard mask + its 15-tap gaussian (sigma ~2.6), clamped."""
    return (_gauss(m, 2.6) + m).clamp(0, 1)


def mask_closing(m: torch.Tensor, n: int = 2) -> torch.Tensor:
    """iw3: 3x3 dilate n times, erode n times, plus the original pixels."""
    x = m.float()
    for _ in range(n):
        x = F.max_pool2d(x, 3, 1, 1)
    for _ in range(n):
        x = -F.max_pool2d(-x, 3, 1, 1)
    return (x + m.float()).clamp(0, 1)


def dilate_lr(m: torch.Tensor, outer: int = 0, inner: int = 0) -> torch.Tensor:
    """iw3 dilate_outer / dilate_inner (right-view based): outer grows the mask right by n px, inner left."""
    x = m.float()
    if outer > 0:
        x = F.max_pool2d(F.pad(x, (outer, 0)), (1, outer + 1), 1)
    if inner > 0:
        x = F.max_pool2d(F.pad(x, (0, inner)), (1, inner + 1), 1)
    return x


class _Frame:
    __slots__ = ("eyes", "masks", "low", "x1", "d", "ms", "luma", "extra", "hw")


class Inpainter:
    PRE, POST = 3, 3

    def __init__(self, model, max_side: int | None = 1280, outer: int = 0, inner: int = 0, feather: float = 4.0,
                 temporal: float = 0.5, blur: float = 0.0, compile: bool = False):
        """model: from load_model. One Inpainter per video (it holds the window). max_side: run the network with the
        eye's longest side at most this (None = full resolution). outer / inner / feather / blur: px at a
        1920-wide eye (scaled). temporal: 0 (off) .. 1 (strong)."""
        self.m = model
        p = next(model.parameters())
        self.dtype, self.device = p.dtype, p.device
        self.seq = model.seq_len
        self.keep_n = self.seq - self.PRE - self.POST
        self.n_pre = level_prefix(model.enc2, model.temporal2)
        self.max_side, self.outer, self.inner = max_side, outer, inner
        self.feather, self.temporal, self.blur = feather, temporal, blur
        self.q: list[tuple[_Frame, bool]] = []       # (frame, real) - real = emitted (not padding)
        self.carry: dict[int, tuple[torch.Tensor, float]] = {}
        self.prev = None                             # (fill, luma) of the last emitted frame
        self.compiled = False
        self._mid_fn, self._tail_fn = self._middle, self.m._tail
        if compile:
            # torch.compile with fixed shapes: ~40 % faster (52 -> 30 ms/frame at 1280 px) after a one-off warm-up
            # of ~100 s, so worth it for long videos. The decoder always gets the same batch (padded), so the
            # compiled graphs are never rebuilt at shot ends.
            self._prefix_fn = torch.compile(self._prefix, dynamic=False)
            self._mid_fn = torch.compile(self._middle, dynamic=False)
            self._tail_fn = torch.compile(self.m._tail, dynamic=False)
            self.compiled = True

    # ---------------------------------------------------------------- network parts
    def _prefix(self, x, ms):
        return self.m._prefix((x - 0.5) / 0.5, ms)

    def _middle(self, d):
        x2 = _run_level(self.m.enc2, self.m.temporal2, d, resume=self.n_pre)
        x3 = _run_level(self.m.enc3, self.m.temporal3, self.m.down2(x2))
        return x2, x3

    # ---------------------------------------------------------------- per frame
    @torch.inference_mode()
    def _prepare(self, left, right, m_left, m_right, extra) -> _Frame:
        """left, right (1,3,H,W) 0..1; m_left, m_right (1,1,H,W) bool damage masks."""
        f = _Frame()
        h_full, w_full = left.shape[-2:]
        sc_px = w_full / 1920
        eyes = torch.cat([left.flip(-1), right]).to(self.dtype)          # left mirrored: both look like right views
        m = mask_closing(torch.cat([m_left.flip(-1), m_right]).float())
        m = dilate_lr(m, max(1, round(self.outer * sc_px)) if self.outer else 0,
                      max(1, round(self.inner * sc_px)) if self.inner else 0)
        f.low = self.max_side is not None and max(h_full, w_full) > self.max_side
        if f.low:
            s = self.max_side / max(h_full, w_full)
            size = (max(8, round(h_full * s / 2) * 2), max(8, round(w_full * s / 2) * 2))
            valid = 1.0 - m
            num = F.interpolate(eyes.float() * valid, size=size, mode="bilinear", antialias=True, align_corners=False)
            den = F.interpolate(valid, size=size, mode="bilinear", antialias=True, align_corners=False)
            low = (num / den.clamp_min(1e-6)).clamp(0, 1).to(self.dtype)
            lm = (F.adaptive_max_pool2d(m, size) > 0).to(self.dtype)
        else:
            low, lm = eyes, m.to(self.dtype)
        h, w = low.shape[-2:]
        a = self.m.align
        ph, pw = (-h) % a, (-w) % a
        if ph or pw:
            low = F.pad(low, (0, pw, 0, ph), mode="replicate")
            lm = F.pad(lm, (0, pw, 0, ph), mode="replicate")
        ms = soft_mask(lm.float()).to(self.dtype)
        f.x1, f.d = (self._prefix_fn if self.compiled else self._prefix)(low * (1 - lm), ms)
        y = (0.2126 * low[:, 0:1] + 0.7152 * low[:, 1:2] + 0.0722 * low[:, 2:3]).float()[..., :h, :w]
        f.luma = F.avg_pool2d(y, 4, 4, ceil_mode=True)
        f.eyes, f.masks, f.ms, f.extra, f.hw = eyes, m > 0.5, ms, extra, (h, w)
        return f

    def push(self, left, right, m_left, m_right, extra=None):
        """Add one frame. Returns a generator of finished (left, right, extra) frames, in order (may be empty)."""
        f = self._prepare(left, right, m_left, m_right, extra)
        if not self.q:
            self.q = [(f, False)] * self.PRE                 # the shot's first frame repeated as context
        self.q.append((f, True))
        if len(self.q) == self.seq:
            out = self._run(list(range(self.PRE, self.PRE + self.keep_n)), list(range(self.PRE + self.keep_n, self.seq)))
            self.q = self.q[self.keep_n:]
            return out
        return iter(())

    def flush(self):
        """End of a shot: emit everything still held; smoothing restarts after it."""
        if not self.q:
            self.prev, self.carry = None, {}
            return iter(())
        n_real = len(self.q)
        last = self.q[-1][0]
        while len(self.q) < self.seq:
            self.q.append((last, False))
        out = self._run(list(range(self.PRE, n_real)), [], reset=True)
        self.q = []
        return out

    # ---------------------------------------------------------------- per window
    @torch.inference_mode()
    def _run(self, keep, ahead, reset=False):
        keep = [k for k in keep if self.q[k][1]]
        ahead = [k for k in ahead if self.q[k][1]]
        fr = [f for f, _ in self.q]
        run = keep + ahead
        preds = []
        if run:
            full = self.seq - self.PRE                         # compiled: always decode the same number of frames
            runp = run + [run[-1]] * (full - len(run)) if self.compiled and len(run) < full else run
            it = torch.as_tensor(runp, device=self.device)
            for e in (0, 1):                                  # one eye's window at a time: half the peak memory
                x2, x3 = self._mid_fn(torch.cat([f.d[e:e + 1] for f in fr]))
                x1 = torch.cat([fr[k].x1[e:e + 1] for k in runp])
                preds.append(self._tail_fn(x1, x2.index_select(0, it), x3.index_select(0, it))[:len(run)])
                del x2, x3, x1
        carry, self.carry = self.carry, {}
        for j, k in enumerate(ahead):
            self.carry[id(fr[k])] = (torch.stack([preds[0][len(keep) + j], preds[1][len(keep) + j]]), SEAM[j])
        frames = [(fr[k], torch.stack([preds[0][j], preds[1][j]])) for j, k in enumerate(keep)]
        return self._compose_all(frames, carry, reset)

    def _compose_all(self, frames, carry, reset):
        with torch.inference_mode():
            for f, p in frames:
                c = carry.get(id(f))
                if c is not None:                             # cross-fade over the window seam
                    p = c[1] * c[0] + (1 - c[1]) * p
                yield self._compose(f, p)
            if reset:
                self.prev, self.carry = None, {}

    def _compose(self, f, p):
        h, w = f.hw
        h_full, w_full = f.eyes.shape[-2:]
        p = p[..., :h, :w].float().clamp(0, 1)
        ms = f.ms[..., :h, :w].float()
        if self.blur > 0:
            p = _gauss(p, self.blur * w / 1920)
        if self.temporal > 0 and self.prev is not None and self.prev[0].shape == p.shape:
            pf, pl = self.prev
            motion = F.max_pool2d((f.luma - pl).abs(), 5, 1, 2)
            still = F.interpolate(torch.exp(-(motion / 0.03) ** 2), size=(h, w), mode="bilinear", align_corners=False)
            p = p + (0.9 * self.temporal) * still * (pf - p)
        self.prev = (p, f.luma)
        if f.low:
            reach = F.interpolate(F.max_pool2d(ms, 3, 1, 1), size=(h_full, w_full), mode="bilinear", align_corners=False)
            wgt = torch.maximum(soft_mask(f.masks.float()), reach)
            fill = F.interpolate(p, size=(h_full, w_full), mode="bicubic", align_corners=False).clamp(0, 1)
        else:
            wgt, fill = ms, p
        if self.feather > 0:
            wgt = torch.maximum(wgt, (2.0 * _gauss(wgt, self.feather * w_full / 1920 / 2)).clamp(max=1.0))
        res = f.eyes.float() * (1 - wgt) + fill * wgt
        return res[0:1].flip(-1), res[1:2], f.extra
