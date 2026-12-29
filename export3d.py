"""Exports from the 16-bit depth master (never from 8-bit): depth files, the RGB | depth compare and stereo 3D
(stretched or inpainted with Rowan's inpainting model). Live-3D RGBD was removed 12-25. Everything streams frame by frame from
the source video and the depth master; the source's audio is copied in.

Depth: the grey is disparity relative to the nearest surface (n: 1 = nearest, 0 = infinitely far / sky; the D8 target
encoding, linear with soft knees at both ends, used by D8 and later). The D6 log / D7 sqrt decodings were removed 11-26.
Stereo: shift per eye = 0.5 * strength% * width * (n - convergence) px (Crossview's formula); n == convergence sits on
the screen. Edge fix (rowan3d converter/edges.py): at depth edges the near side is grown slightly over the object's
soft colour fringe, so the fringe moves with the object and the disocclusion is bordered (and inpainted) from clean
background; dilate out / in grow / shrink near objects further. Counts are px at a 1920-wide frame.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from . import images, video_io
from .rowan3d import dibr, edges

LOG = logging.getLogger("h3_depth")


def _dev():
    import comfy.model_management as mm
    return mm.get_torch_device()


def _blur(g: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.05:
        return g
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=g.device, dtype=g.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    g = F.conv2d(F.pad(g, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(g, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def nearness(g: torch.Tensor) -> torch.Tensor:
    return g.clamp(0, 1)


class DepthPrep:
    """16-bit depth frame -> disparity n (1,1,H,W) at the output size, smoothed, decoded, edge-fixed."""

    def __init__(self, out_hw, smooth, edge_x, edge_y, dilate_out, dilate_in):
        self.hw, self.smooth = out_hw, smooth
        self.ex, self.ey, self.do, self.di = edge_x, edge_y, dilate_out, dilate_in

    @torch.inference_mode()
    def __call__(self, d16: np.ndarray) -> torch.Tensor:
        g = torch.from_numpy(d16.astype(np.float32)).to(_dev())[None, None].div_(65535.0)
        g = _blur(g, self.smooth)                       # in the stored grey, at the depth's own size (as Crossview)
        if tuple(g.shape[-2:]) != tuple(self.hw):
            g = F.interpolate(g, size=self.hw, mode="bilinear", align_corners=False)
        n = nearness(g)
        return edges.edge_fix(n[0, 0], self.ex, self.ey, self.do, self.di)[None, None]


def _rgb_t(frame: np.ndarray) -> torch.Tensor:
    frame = frame if frame.flags.writeable else frame.copy()      # torch wants memory it may write to
    return torch.from_numpy(frame).to(_dev()).permute(2, 0, 1)[None].float().div_(255.0)


def _u8(x: torch.Tensor) -> np.ndarray:
    """(1,3,H,W) 0..1 -> (H,W,3) uint8."""
    return (x[0].permute(1, 2, 0).clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).contiguous().cpu().numpy()


def output_size(src: dict, long_side: int) -> tuple[int, int]:
    w, h = src["width"], src["height"]
    if long_side and max(w, h) > long_side:
        s = long_side / max(w, h)
        w, h = round(w * s / 2) * 2, round(h * s / 2) * 2
    return w - w % 2, h - h % 2


def _src_reader(depth: dict, w: int, h: int) -> video_io.FrameReader:
    s = depth["source"]
    return video_io.FrameReader(s["path"], w, h, start=s["start"], duration=s["duration"],
                                fps=Fraction(s["fps"]) if s.get("resample") else None,
                                scale=(w, h) != (s["width"], s["height"]), scale_flags="area" if w < s["width"] else "bicubic")


def _depth_reader(depth: dict) -> video_io.FrameReader:
    return video_io.FrameReader(depth["path"], depth["width"], depth["height"], scale=False, gray16=True)


def _audio(depth: dict, use_audio: bool) -> dict:
    s = depth["source"]
    if not use_audio or not s.get("audio"):
        return {}
    return {"audio_src": s["path"], "audio_start": s["start"],
            "audio_dur": depth["frames"] / float(Fraction(depth["fps"]))}


def _frames(n_total, *readers):
    """zip of the readers' frames, at most n_total."""
    i = 0
    while i < n_total:
        fs = [r.read() for r in readers]
        if any(f is None for f in fs):
            break
        yield fs
        i += 1


# ------------------------------------------------------------------------------------------------ depth exports
class DebugOverlay:
    """The compare video's debug view on the depth half: a top bar coloured by how many source frames shared this
    frame's latent (green 4 = normal, amber 2, red 1; blue = the grid's 1-frame latent at every 17th frame) with
    "N frames per latent, window w / n", and a timeline strip at the bottom: the whole video's packing, white ticks at
    window starts, and a playhead."""
    COLORS = {4: (60, 160, 90), 2: (230, 165, 40), 1: (215, 55, 55), 0: (70, 120, 220)}

    def __init__(self, depth: dict, W: int, H: int):
        dbg = depth["debug"]
        self.per, self.win, self.n_win = dbg["per_latent"], dbg["window"], depth["windows"]
        self.W, self.H = W, H
        self.bar, self.strip = max(18, H // 22), max(10, H // 40)
        self.font = ImageFont.load_default(size=int(self.bar * 0.72))
        n = len(self.per)
        lv, last = [], 4
        for p in self.per:                     # the timeline shows the packing level, not the grid's key frames
            last = p or last
            lv.append(last)
        cols = np.minimum(np.arange(W) * n // W, n - 1)
        line = np.array([self.COLORS[lv[c]] for c in cols], np.uint8)
        starts = [i for i in range(1, n) if self.win[i] != self.win[i - 1]]
        for s in starts:
            line[min(W - 1, s * W // n)] = 255
        self.timeline = np.repeat(line[None], self.strip, 0)

    @property
    def top(self):
        return self.bar

    def draw(self, img: np.ndarray, i: int) -> np.ndarray:
        if i >= len(self.per):
            return img
        p, w = self.per[i], self.win[i]
        img = img.copy()
        img[:self.bar] = self.COLORS[p]
        img[-self.strip:] = self.timeline
        x = min(self.W - 1, i * self.W // len(self.per))
        img[-self.strip - 3:, max(0, x - 1):x + 2] = 255
        im = Image.fromarray(img)
        text = (f"{p} frame{'s' if p > 1 else ''} per latent" if p else "1-frame grid latent") + \
               f"   window {w} / {self.n_win}" + ("   (new window)" if i and self.win[i - 1] != w else "")
        ImageDraw.Draw(im).text((8, self.bar // 2), text, font=self.font, fill=(255, 255, 255), anchor="lm",
                                stroke_width=2, stroke_fill=(0, 0, 0))
        return np.asarray(im)


DEBUG = ("latents", "strength", "convergence", "focus")
BAND = 0.03                        # fixed convergence: how far from the screen's depth still counts as on the screen


class StereoDebug:
    """The 3D settings drawn on the picture, each on its own switch: 'strength' and 'convergence' as text at the top
    left (under DebugOverlay's bar when that is on), 'focus' as a red tint on what the convergence was read from: the
    subject with auto convergence; when it is fixed, or no subject was found, everything at the screen's depth."""

    def __init__(self, show, auto, strength, convergence, H, top=0):
        self.show, self.auto, self.s, self.c = set(show), auto or {}, strength, convergence
        self.size = max(13, H // 24)
        self.top = top + self.size // 3
        self.font = ImageFont.load_default(size=self.size)

    def values(self, i):
        g = lambda k, v: float(self.auto[k][min(i, len(self.auto[k]) - 1)]) if k in self.auto else v     # noqa: E731
        return g("strength", self.s), g("convergence", self.c)

    def sample(self, i):                                         # the measured frame at or before frame i
        return max(0, int(np.searchsorted(self.auto["at"], i, side="right")) - 1)

    def text(self, img: np.ndarray, i: int) -> np.ndarray:
        s, c = self.values(i)
        lost = "convergence" in self.auto and self.auto["sure"][self.sample(i)] < 0.5
        lines = ([f"Strength {s:.1f}%" + (" auto" if "strength" in self.auto else "")] if "strength" in self.show else []) + \
                ([f"Convergence {c:.2f}" + (" auto" if "convergence" in self.auto else "") + (", no clear subject" if lost else "")] if "convergence" in self.show else [])
        if not lines:
            return img
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        x, y, pad = self.size // 3, self.top, self.size // 4
        for t in lines:
            w = dr.textlength(t, font=self.font)
            dr.rectangle((x, y, x + w + 2 * pad, y + self.size * 1.35), fill=(0, 0, 0))
            dr.text((x + pad, y + self.size * 0.68), t, font=self.font, fill=(255, 255, 255), anchor="lm")
            y += self.size * 1.5
        return np.array(im)

    def tint(self, x: torch.Tensor, n: torch.Tensor, i: int) -> torch.Tensor:
        """x (1, 3, H, W) 0..1, n (1, 1, h, w) nearness"""
        if "focus" not in self.show:
            return x
        if "convergence" in self.auto and self.auto["sure"][self.sample(i)] >= 0.5:
            f = self.auto["focus"][self.sample(i)]
            f = torch.from_numpy(f).to(x.device)[None, None].float() / 255.0
            m = ((F.interpolate(f, x.shape[-2:], mode="bicubic", align_corners=False) - 0.35) / 0.3).clamp(0, 1) * 0.45
        else:
            d = F.interpolate(n.float(), x.shape[-2:], mode="bilinear", align_corners=False)
            m = ((1 - (d - self.values(i)[1]).abs() / BAND) * 2).clamp(0, 1) * 0.55
        return x * (1 - m) + torch.tensor([1.0, 0.0, 0.0], device=x.device).view(1, 3, 1, 1) * m


def analyse_auto3d(depth: dict, progress=None, **settings) -> dict:
    from . import auto3d
    w, h = depth["source"]["width"], depth["source"]["height"]
    s = min(1.0, 448 / max(w, h))
    size = max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)
    return auto3d.analyse(depth, lambda: (_src_reader(depth, *size), _depth_reader(depth)), progress=progress, **settings)


def pick_auto(r: dict, strength: bool, convergence: bool) -> dict:
    """what save_3d and StereoDebug need of analyse_auto3d's result, for the settings that are on"""
    return {k: r[k] for k in ("at", "focus", "sure", *(("strength", "range") if strength else ()),
                              *(("convergence",) if convergence else ()))}


def save_depth(depth: dict, kind: str, base: str, invert: bool, use_audio: bool, progress=None,
               debug=(), stereo: "StereoDebug | None" = None) -> list[str]:
    """kind: 'ffv1' | 'png16' | 'preview' | 'compare'. base: output path without extension. debug: the compare video's
    depth half gets DebugOverlay (packing and windows) when it holds 'latents'; its picture half gets `stereo`."""
    fps, n = Fraction(depth["fps"]), depth["frames"]
    W, H = depth["width"], depth["height"]
    still = depth["source"].get("still")                                # a picture: one .png whatever the kind
    if still and kind in ("ffv1", "png16"):
        with _depth_reader(depth) as dr:
            d = dr.read()
        return [images.save16(base + ".png", 65535 - d if invert else d)]
    if kind == "ffv1" and not invert:
        # the master as it is, plus the audio: a stream copy, bit-exact
        out = base + ".mkv"
        a = _audio(depth, use_audio)
        cmd = [video_io.ffmpeg(), "-y", "-v", "error", "-nostdin", *video_io.FILES_ONLY, "-i", depth["path"]]
        if a:
            cmd += ["-ss", f"{a['audio_start']:.6f}", "-t", f"{a['audio_dur']:.6f}", *video_io.FILES_ONLY, "-i", a["audio_src"],
                    "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-c:v", "copy", out]
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=video_io.NO_WINDOW)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[-600:]}")
        return [out]
    if kind in ("ffv1", "png16"):
        out = base + (".mkv" if kind == "ffv1" else "")
        wr = video_io.VideoWriter(out, W, H, fps, kind="ffv1_gray16" if kind == "ffv1" else "png16",
                                  **(_audio(depth, use_audio) if kind == "ffv1" else {}))
        with _depth_reader(depth) as dr:
            for i, (d,) in enumerate(_frames(n, dr)):
                wr.put(65535 - d if invert else d)
                if progress and i % 8 == 0:
                    progress(i, n)
        wr.close()
        return [out]
    out = base + (".mp4" if not still else "_8bit.png" if kind == "preview" else ".png")
    if kind == "preview":
        wr = images.StillWriter(out) if still else video_io.VideoWriter(out, W, H, fps, kind="h264", crf=14, **_audio(depth, use_audio))
        with _depth_reader(depth) as dr:
            for i, (d,) in enumerate(_frames(n, dr)):
                g = (d.astype(np.float32) / 257.0)
                g = 255.0 - g if invert else g
                g8 = np.clip(g + 0.5, 0, 255).astype(np.uint8)
                wr.put(np.repeat(g8[..., None], 3, -1))
                if progress and i % 8 == 0:
                    progress(i, n)
        wr.close()
        return [out]
    # compare: RGB at the depth's size | depth
    overlay = DebugOverlay(depth, W, H) if "latents" in debug and depth.get("debug") else None
    wr = images.StillWriter(out) if still else video_io.VideoWriter(out, 2 * W, H, fps, kind="h264", crf=14, **_audio(depth, use_audio))
    with _src_reader(depth, W, H) as sr, _depth_reader(depth) as dr:
        for i, (rgb, d) in enumerate(_frames(n, sr, dr)):
            g = d.astype(np.float32) / 257.0
            g = 255.0 - g if invert else g
            g8 = np.clip(g + 0.5, 0, 255).astype(np.uint8)
            dimg = np.repeat(g8[..., None], 3, -1)
            if stereo and stereo.show:
                if "focus" in stereo.show:
                    n01 = torch.from_numpy(d.astype(np.float32)).to(_dev())[None, None].div_(65535.0)
                    rgb = _u8(stereo.tint(_rgb_t(rgb), n01, i))
                rgb = stereo.text(rgb, i)
            if overlay:
                dimg = overlay.draw(dimg, i)
            wr.put(np.concatenate([rgb, dimg], axis=1))
            if progress and i % 8 == 0:
                progress(i, n)
    wr.close()
    return [out]


# ---------------------------------------------------------------------------------------------------- 3D exports
EYES = {"_3D_RLF": "_3D_LRF", "_3D_LRF": "_3D_RLF"}                    # cross-eyed (right eye left), parallel


def swapped_name(path: str) -> str:
    """clip_H3depth_001_3D_RLF_inpaint.mp4 <-> clip_H3depth_001_3D_LRF_inpaint.mp4"""
    d, name = os.path.split(path)
    m = re.fullmatch(r"(.+_H3depth_\d{3,})(_3D_RLF|_3D_LRF)((?:_inpaint)?\.(?:mp4|png))", name)
    if not m:
        raise ValueError(f"Not one of our 3D files: {name}")
    return os.path.join(d, m[1] + EYES[m[2]] + m[3])


def swap_eyes(path: str, crf: int, progress=None) -> str:
    """Save a finished 3D video with its eyes the other way round, next to it (cross-eyed <-> parallel). The halves only
    change places, with no resizing or colour conversion; the sound is copied. Encoded a little finer than the first time, since it is
    compressed again. An existing file is kept."""
    out = swapped_name(path)
    if os.path.exists(out):
        return out
    if images.is_image(path):
        return images.swap_halves(path, out)
    info = video_io.probe(path)
    part = out + ".part"
    cmd = [video_io.ffmpeg(), "-y", "-v", "error", "-nostdin", "-nostats", "-progress", "pipe:1", *video_io.FILES_ONLY, "-i", path, "-filter_complex",
           "[0:v:0]split[a][b];[a]crop=iw/2:ih:iw/2:0[r];[b]crop=iw/2:ih:0:0[l];[r][l]hstack[v]", "-map", "[v]", "-map", "0:a?",
           "-c:a", "copy", "-c:v", "libx264", "-preset", "medium", "-crf", str(max(0, min(40, crf) - 2)), "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags",
           "+faststart", "-f", "mp4", part]
    try:
        with tempfile.TemporaryFile() as err:                           # a file, so a full pipe can't stall ffmpeg
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, creationflags=video_io.NO_WINDOW)
            for line in p.stdout:
                k, _, v = line.strip().partition("=")
                if progress and k == "frame" and v.strip().isdigit():
                    progress(min(1.0, int(v) / max(info["duration"] * float(info["fps"]), 1)))
            if p.wait():
                err.seek(0)
                raise RuntimeError(f"ffmpeg failed: {err.read().decode(errors='replace')[-400:]}")
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return out


_INPAINT_MODELS = {}


def _inpaint_model(path: str):
    from .rowan_inpaint import load_model
    key = (path, os.path.getmtime(path))
    if key not in _INPAINT_MODELS:
        _INPAINT_MODELS.clear()
        _INPAINT_MODELS[key] = load_model(path, device=str(_dev()))
    return _INPAINT_MODELS[key]


def save_3d(depth: dict, mode: str, base: str, *, cross_eyed: bool, strength: float, convergence: float,
            smooth: float, edge_x: int, edge_y: int, dilate_out: int,
            dilate_in: int, long_side: int, inpaint_path: str | None, inpaint_size: int, crf: int, use_audio: bool,
            progress=None, sidecar: bool = True, auto: dict | None = None, debug=()) -> list[str]:
    """auto: per frame 'strength' (with 'range') and / or 'convergence' from auto3d, in place of the fixed ones.
    debug: what to draw on both eyes (DEBUG). sidecar: also write a .json with the settings. mode: 'stretch' | 'inpaint'. Returns the written files."""
    fps, n = Fraction(depth["fps"]), depth["frames"]
    w, h = output_size(depth["source"], long_side)
    prep = DepthPrep((h, w), smooth, edge_x, edge_y, dilate_out, dilate_in)
    auto = auto or {}
    bar = DebugOverlay(depth, w, h) if "latents" in debug and depth.get("debug") else None
    dbg = StereoDebug(debug, auto, strength, convergence, h, bar.top if bar else 0)
    marked = bar is not None or bool(dbg.show & {"strength", "convergence"})

    from .long_video import make_room
    make_room(3e9 if mode == "inpaint" else 1.5e9)               # H3 may still fill the card

    def at(i):                                                   # -> px per unit of nearness and eye, the screen's depth
        s, c = dbg.values(i)
        if "strength" in auto:
            s /= float(auto["range"][min(i, len(auto["range"]) - 1)])
        return 0.5 * s / 100.0 * w, c
    t0 = time.perf_counter()
    audio = _audio(depth, use_audio)
    settings = {"strength_pct": strength, "convergence": convergence, "encoding": "linear",
                "smoothing_px": smooth, "edge_x": edge_x, "edge_y": edge_y,
                "dilate_out": dilate_out, "dilate_in": dilate_in, "layout": "crossview" if cross_eyed else "sbs"}

    tag = "_3D_RLF" if cross_eyed else "_3D_LRF"
    still = depth["source"].get("still")
    out = base + tag + ("_inpaint" if mode == "inpaint" else "") + (".png" if still else ".mp4")
    wr = images.StillWriter(out) if still else video_io.VideoWriter(out, 2 * w, h, fps, kind="h264", crf=crf, **audio)
    inp = None
    if mode == "inpaint":
        from .rowan_inpaint import Inpainter
        inp = Inpainter(_inpaint_model(inpaint_path), max_side=inpaint_size or None)

    done = 0

    def emit(left, right):
        nonlocal done
        pair = [right, left] if cross_eyed else [left, right]
        if marked:                                                # the same place in both eyes: it sits on the screen
            pair = [dbg.text(bar.draw(_u8(e), done) if bar else _u8(e), done) for e in pair]
            wr.put(np.concatenate(pair, axis=1))
        else:
            wr.put(_u8(torch.cat(pair, dim=3)))
        done += 1

    with _src_reader(depth, w, h) as sr, _depth_reader(depth) as dr, torch.inference_mode():
        for i, (rgb, d) in enumerate(_frames(n, sr, dr)):
            x = _rgb_t(rgb)
            n_ = prep(d)
            k, conv = at(i)
            x = dbg.tint(x, n_, i)                                # before the shift, so it moves with the object
            shift = k * (n_ - conv)
            left, hl, sl = dibr.warp_eye(x, shift, +1)
            right, hr, srr = dibr.warp_eye(x, shift, -1)
            if inp is None:
                emit(left, right)
            else:
                for lft, rgt, _ in inp.push(left, right, hl | sl, hr | srr):
                    emit(lft, rgt)
            if progress and i % 4 == 0:
                progress(i, n)
        if inp is not None:
            for lft, rgt, _ in inp.flush():
                emit(lft, rgt)
    wr.close()
    LOG.info("[H3 depth] %s: %d frames %dx%d in %.1f s", os.path.basename(out), wr.count, 2 * w, h,
             time.perf_counter() - t0)
    if not sidecar:
        return [out]
    side = base + tag + ".json"
    with open(side if mode != "inpaint" else base + tag + "_inpaint.json", "w", encoding="utf-8") as fh_:
        json.dump({"input": depth["source"].get("original") or depth["source"]["path"], "output": out, "frames": wr.count, "fps": float(fps),
                   "settings": {**settings, "inpaint": mode == "inpaint"}}, fh_, indent=1)
    return [out]
