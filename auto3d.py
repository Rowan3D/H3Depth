"""Auto 3D strength and auto convergence for the 3D export, after Rowan's iw3-auto3d and Rowan3D.

Solved in two passes: the depth of the whole video is finished before the 3D is made, so every shot is measured as a
whole first. Nothing guesses at the start of a shot, lags behind the picture or reacts to a single frame.

  strength     CLIP (ViT-B/32) rates how close each shot is, 0 = extreme wide .. 1 = extreme close-up (iw3-auto3d:
               three crops, six shot sizes, several phrasings each). min / typical / max turn that into the 3D strength,
               a medium shot getting the typical one. It counts for the depth the shot really has (its far 2 % to near
               90 %, at its fullest over seconds), so a shot that uses little of the video's depth range is not flat.
               Something much nearer than the rest widens that range, so it never leaps out of the picture.
  convergence  the subject goes on the screen: the median depth of what iw3's saliency net marks most clearly
               (Rowan3D_MoGe3), read from H3's own depth, the same map the picture is shifted by. The Convergence
               setting moves the screen from there, by up to half of the shot's depth range either way.
  cuts         a picture whose layout changes far more in one frame than in any frame around it, whatever the brightness
               (12-27: dark cuts and cuts between similar shots were missed, and the values then slid over 1-2 s), or a
               frame CLIP finds unlike the one before it (cosine < 0.70, iw3-auto3d's limit; < 0.90 when sudden) that
               also stands out from the frames around it. A flash is not a cut.
  over time    inside a shot a rolling median, then a Gaussian, centred on the frame (no delay); a shot whose value
               hardly changes gets one value. "per shot": one value for each shot. "never jumps": cuts are ignored."""
from __future__ import annotations

import logging
import math
import os
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG = logging.getLogger("h3_depth")
HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_FILE, SOD_FILE = "clip_vitb32_laion400m_visual_fp16.pth", "iw3_sod_v1.pth"
MODES = ("follow", "per shot", "never jumps")
#             median +- s, Gaussian s, still when it changes by less than this much strength
STABILITY = {"low": (0.7, 0.4, 0.25), "medium": (2.0, 1.0, 0.5), "high": (4.0, 2.0, 0.8), "very high": (8.0, 4.0, 1.2)}
CUT_THUMB, CUT_COS = 0.05, 0.70     # another picture showing something else, or
JUMP_THUMB, JUMP_COS, JUMP = 0.08, 0.90, 4.0      # a sudden jump (against the frames before) to something similar
SPIKE, SPIKE_MIN = 6.0, 0.05        # layout change against the frames around it, and at least this much (1 - correlation)
STANDS_OUT = 0.8                   # CLIP's cuts: less than this is a shaking camera
PER_SECOND = 6                     # measured frames
NEAR_SHARE = 0.6                   # the nearest thing gets at most 1 / NEAR_SHARE of the strength
R_MIN = 0.4                        # a flat shot (a wall) is not stretched to more than 1 / R_MIN of its depth


# ------------------------------------------------------------------------------------------------ the two small nets
class _Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.Module()
        self.attn.in_proj_weight = nn.Parameter(torch.empty(3 * width, width))
        self.attn.in_proj_bias = nn.Parameter(torch.empty(3 * width))
        self.attn.out_proj = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(width, width * 4)
        self.mlp.c_proj = nn.Linear(width * 4, width)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = F.linear(self.ln_1(x), self.attn.in_proj_weight, self.attn.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, N, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        x = x + self.attn.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))
        h = self.mlp.c_fc(self.ln_2(x))
        return x + self.mlp.c_proj(h * torch.sigmoid(1.702 * h))             # QuickGELU


class _ClipVisual(nn.Module):
    """OpenCLIP ViT-B/32, image half only"""

    def __init__(self, width=768, layers=12, heads=12, patch=32, size=224, dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, patch, patch, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty((size // patch) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(_Block(width, heads) for _ in range(layers))
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.empty(width, dim))

    def forward(self, x):
        x = self.conv1(x.to(self.conv1.weight.dtype)).flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1), x], 1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        for b in self.transformer.resblocks:
            x = b(x)
        return self.ln_post(x[:, 0]) @ self.proj


class Closeness:
    """rgb [1, 3, H, W] 0..1 -> (closeness 0..1, embedding [512])"""
    SIZE = 224

    def __init__(self, path, dev):
        meta = torch.load(os.path.join(HERE, "auto3d_data", "autodiv_prompts.pt"), map_location="cpu", weights_only=True)
        self.text, self.values = meta["text"].float().to(dev), meta["values"].float().to(dev)
        self.temp, self.calib = float(meta["temperature"]), tuple(meta["calib"])
        m = _ClipVisual()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net = m.eval().to(dev, torch.float16 if torch.device(dev).type == "cuda" else torch.float32)
        self.mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=dev).view(1, 3, 1, 1)

    def __call__(self, rgb):
        S, (H, W) = self.SIZE, rgb.shape[-2:]
        s = S / min(H, W)
        h, w = max(S, round(H * s)), max(S, round(W * s))
        x = F.interpolate(rgb, size=(h, w), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        at = [(0, 0), (0, (w - S) // 2), (0, w - S)] if w > S else [(0, 0), ((h - S) // 2, 0), (h - S, 0)] if h > S else [(0, 0)]
        e = self.net(torch.cat([(x[..., t:t + S, l:l + S] - self.mean) / self.std for t, l in at])).float()
        e = F.normalize(F.normalize(e, dim=-1).mean(0, keepdim=True), dim=-1)
        p = (self.temp * e @ self.text.T).softmax(-1)
        return float((self.calib[0] * (p @ self.values) + self.calib[1]).clamp(0, 1)), e[0]


class Saliency:
    """rgb [1, 3, H, W], near [1, 1, h, w] (1 = near) -> [192, 192] 0..1, iw3's sod_v1"""
    SIZE = 192

    def __init__(self, path, dev):
        from .auto3d_data.u2netp import U2NETP
        sd = torch.load(path, map_location="cpu", weights_only=True)
        net = U2NETP(in_ch=6)
        net.load_state_dict({k[len("u2netp."):]: v for k, v in sd["state_dict"].items() if k.startswith("u2netp.")})
        self.net = net.eval().fuse().to(dev)

    def __call__(self, rgb, near):
        s = (self.SIZE, self.SIZE)
        r = F.interpolate(rgb, s, mode="bilinear", align_corners=False)
        d = F.interpolate(near, s, mode="bilinear", align_corners=False).clamp(0, 1)
        return self.net(torch.cat([r, d, d.sqrt(), d * d], 1))[0, 0].float()


# ------------------------------------------------------------------------------------------------ measuring
def _wquant(x, w, q):
    x, o = torch.sort(x.flatten())
    c = torch.cumsum(w.flatten()[o], 0)
    return float(x[torch.searchsorted(c, q * c[-1]).clamp(max=x.numel() - 1)])


def _subject(sal, near, far_, near_):
    """-> (the subject's median depth, the map it was read from [192, 192] 0..1, how sure 0..1). The median over the
    saliency is the depth with the least saliency-weighted distance to everything marked, so two people at different
    depths work too. Without a clear subject (a forest, a landscape) it goes to the neutral: between the depth in the
    middle of the frame and the middle of the shot's depth range."""
    peak = float(sal.amax())
    w = ((sal / max(peak, 1e-9) - 0.35) / 0.4).clamp(0, 1)                 # what is clearly marked, not the haze around it
    sure = min(1.0, max(0.0, (peak - 0.35) / 0.25)) * min(1.0, float(w.mean()) / 0.004)      # subjects peak at 0.9, none at 0.3
    y = torch.linspace(-1, 1, sal.shape[0], device=sal.device)
    plain = (_wquant(near, torch.exp(-(y[:, None] ** 2 + y[None] ** 2) / 0.5), 0.5) + (far_ + near_) / 2) / 2
    return sure * _wquant(near, w + 1e-9, 0.5) + (1 - sure) * plain, w, sure


def _layout(thumb):
    """a thumbnail without its brightness and contrast (little contrast counts as noise)"""
    g = thumb.flatten() - thumb.mean()
    return g / max(float(g.pow(2).mean().sqrt()), 0.01)


def find_cuts(change, clip_cuts, small, at):
    """change: per frame 1 - correlation of its layout with the frame before; clip_cuts: frames CLIP called a cut;
    small: per frame a tiny grey layout; at: the measured frames -> the first frames of the shots"""
    n, w = len(change), 12
    c = np.concatenate([np.zeros(w), change, np.zeros(w)])
    cuts = [0]
    for i in range(1, n):
        if change[i] < SPIKE_MIN and i not in clip_cuts:
            continue
        around = np.concatenate([c[i:i + w], c[i + w + 1:i + 2 * w + 1]])
        # the second largest: another cut close by may be as strong, held animation frames repeat more often
        ratio = change[i] / max(np.partition(around, -2)[-2], 0.003)
        if (change[i] >= SPIKE_MIN and ratio >= SPIKE) or (i in clip_cuts and ratio >= STANDS_OUT):
            a = cuts[-1]
            if a and i - a <= 6 and float((small[a - 1] * small[i]).mean()) > 0.8:
                cuts.pop()                                             # back to the same picture: a flash
            else:
                cuts.append(i)
    at, out = np.asarray(at), [0]                                      # every shot needs a measured frame
    for a, b in zip(cuts[1:], [*cuts[2:], n]):
        if ((at >= a) & (at < b)).any() and ((at >= out[-1]) & (at < a)).any():
            out.append(a)
    return out


@torch.inference_mode()
def measure(frames, n, fps, clip, sod, dev, progress=None):
    """frames: iterator of (rgb uint8 [h, w, 3], depth uint16 [H, W]) for every frame -> dict of per-sample arrays plus
    'cuts' (frames that start a shot)."""
    step = max(1, round(float(fps) / PER_SECOND))
    at, close, subj, far, near, edge, focus, sure, cuts, change, small = [], [], [], [], [], [], [], [], [0], [], []
    prev, moves = None, []
    count = 0
    for i, (rgb8, d16) in enumerate(frames):
        count = i + 1
        rgb = torch.from_numpy(np.ascontiguousarray(rgb8).copy()).to(dev).permute(2, 0, 1)[None].float() / 255.0
        thumb = F.interpolate(rgb, size=(18, 32), mode="area")
        flat, emb = _layout(thumb), None
        tiny = _layout(F.interpolate(thumb.mean(1, keepdim=True), size=(9, 16), mode="area")).cpu().numpy().astype(np.float16)
        small.append(tiny)
        change.append(0.0 if prev is None else max(0.0, 1.0 - float((flat * prev[2]).mean())))
        if prev is not None:
            move = float((thumb - prev[0]).abs().mean())
            if move > CUT_THUMB:
                c, emb = clip(rgb)
                cos = float(emb @ clip(prev[1])[1])
                if cos < CUT_COS or (cos < JUMP_COS and move > JUMP_THUMB and move > JUMP * float(np.median(moves or [0]))):
                    cuts.append(i)
                    moves = []
            moves = [*moves[-11:], move]
        prev = (thumb, rgb, flat)
        if (i - cuts[-1]) % step == 0:
            if emb is None:
                c, emb = clip(rgb)
            d = torch.from_numpy(d16.astype(np.float32)).to(dev)[None, None] / 65535.0
            d = F.interpolate(d, (Saliency.SIZE, Saliency.SIZE), mode="area")
            q = torch.quantile(d.flatten(), torch.tensor([0.02, 0.90, 0.98, 0.998], device=d.device)).tolist()
            s, w, ok = _subject(sod(rgb, (d - q[0]) / max(q[2] - q[0], 1e-3)), d[0, 0], q[0], q[1])
            sure.append(ok)
            band = max(2, Saliency.SIZE // 32)
            sides = torch.cat([d[0, 0, :, :band], d[0, 0, :, -band:]], 1)
            at.append(i); close.append(c); subj.append(s); far.append(q[0]); near.append(max(q[1], q[0] + NEAR_SHARE * (q[3] - q[0])))
            edge.append(float(torch.quantile(sides, 0.95)))
            focus.append((F.interpolate(w[None, None], (96, 96), mode="area")[0, 0] * 255).to(torch.uint8).cpu().numpy())
        if progress and i % 8 == 0:
            progress(i, n)
    return {"at": np.array(at), "close": np.array(close), "subj": np.array(subj), "far": np.array(far), "near": np.array(near),
            "edge": np.array(edge), "focus": np.stack(focus) if focus else np.zeros((0, 96, 96), np.uint8), "sure": np.array(sure),
            "cuts": find_cuts(np.array(change), set(cuts[1:]), small, at), "n": count}


# ------------------------------------------------------------------------------------------------ solving
def strength_curve(c, lo, typical, hi):
    """lo at c = 0, hi at c = 1, typical at c = 0.5 (iw3-auto3d)"""
    lo, hi = min(lo, hi), max(lo, hi)
    if hi - lo < 1e-6:
        return np.full_like(c, lo)
    t = min(max((typical - lo) / (hi - lo), 0.02), 0.98)
    return lo + (hi - lo) * np.clip(c, 0, 1) ** (math.log(t) / math.log(0.5))


def _smooth(x, fps, win, sigma, q=50):
    from scipy.ndimage import gaussian_filter1d, percentile_filter
    m = percentile_filter(x, q, size=2 * max(1, round(win * fps)) + 1, mode="nearest")
    return gaussian_filter1d(m, max(1e-3, sigma * fps), mode="nearest")


def solve(m, fps, *, lo, typical, hi, convergence, mode="follow", stability="medium", guard=False):
    """-> per frame: strength (percent of the width, for the shot's own depth range), range (that range), convergence
    (in the depth map's 0..1), subject; and the shots. The strength shown to the user is `strength`."""
    n, fps = m["n"], float(fps)
    cuts = [0] if mode == "never jumps" else m["cuts"]
    win, sigma, still = STABILITY[stability]
    S, R, C, B = (np.zeros(n) for _ in range(4))
    for a, b in zip(cuts, [*cuts[1:], n]):
        k = (m["at"] >= a) & (m["at"] < b)
        t = np.arange(a, b)
        full = lambda y: np.interp(t, m["at"][k], y[k])                                       # noqa: E731
        far, near = _smooth(full(m["far"]), fps, 4, 2, 10), _smooth(full(m["near"]), fps, 4, 2, 90)
        r = np.maximum(near - far, R_MIN)
        close, subj, edge = full(m["close"]), full(m["subj"]), full(m["edge"])
        if mode == "per shot":
            close, subj, r = (np.full(b - a, np.median(v)) for v in (close, subj, r))
            edge = np.full(b - a, np.percentile(edge, 90))
        else:
            close, subj, edge = (_smooth(v, fps, win, sigma) for v in (close, subj, edge))
        r = np.maximum(r, subj - far)                                      # behind the subject at most the full strength
        s = strength_curve(close, lo, typical, hi)
        c = subj + (convergence - 0.5) * r
        if guard:                                                          # nothing cut off by the sides comes out
            c = np.maximum(c, edge)
        c = np.clip(c, 0, 1)
        if np.ptp(s) < still:
            s = np.full(b - a, np.median(s))
        if np.ptp(c) < still / 25:
            c = np.full(b - a, np.median(c))
        S[a:b], R[a:b], C[a:b], B[a:b] = s, r, c, subj
    return {"strength": S, "range": R, "convergence": C, "subject": B, "cuts": m["cuts"], "at": m["at"], "focus": m["focus"],
            "sure": m["sure"]}


def model_path(name):
    import folder_paths
    p = folder_paths.get_full_path("h3_auto3d", name)
    if p is None:
        raise FileNotFoundError(f"Auto 3D needs {name} in models/h3_auto3d. The H3Depth app has a button to "
                                "download it, or get it from huggingface.co/Rowan3D/H3Depth (folder auto3d).")
    return p


def analyse(depth, readers, *, progress=None, **settings):
    """depth: H3 Video Depth's result; readers: () -> (source reader, depth reader)."""
    from . import export3d
    dev, n, fps = export3d._dev(), depth["frames"], Fraction(depth["fps"])
    clip, sod = Closeness(model_path(CLIP_FILE), dev), Saliency(model_path(SOD_FILE), dev)
    sr, dr = readers()
    with sr, dr:
        m = measure(export3d._frames(n, sr, dr), n, fps, clip, sod, dev, progress)
    if not m["n"]:
        raise RuntimeError("Auto 3D: no frames to measure")
    r = solve(m, fps, **settings)
    LOG.info("[H3 depth] auto 3D: %d shots, strength %.1f to %.1f, convergence %.2f to %.2f", len(r["cuts"]),
             r["strength"].min(), r["strength"].max(), r["convergence"].min(), r["convergence"].max())
    return r
