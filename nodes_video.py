"""Long-video depth nodes: the whole H3 depth workflow in five nodes, streaming, no VHS.

  H3 Depth Model Loader    model + depth LoRA (+ its latent continuity module) + VAE + token depth head (head C),
                           comfy kitchen attention, the trained caption's conditioning from a disk cache (no text
                           encoder after the first run)
  H3 Load Video            a video from ComfyUI's input folder (upload), time range, frame rate; nothing is decoded yet
  H3 Video Depth (long)    depth of the whole range, window by window with the latent tail carried over; writes a
                           16-bit depth master and passes it on
  H3 Save Depth            16-bit FFV1 / 16-bit PNG frames / 8-bit preview / RGB | depth compare, with audio
  H3 Save 3D               cross-eyed / parallel stereo (stretched or inpainted with Rowan's model), with
                           Crossview's strength options; with audio

11-26 cleanup: only the current method is left. Always on: head C token decoding, the trained guide encode, the
context fix, linear (D8+) depth, comfy kitchen attention, LoRA strength 1. Removed: the stock VAE / conv heads, the v5
RGB edge head (trained for the D8 conv head), the D6 log / D7 sqrt decodings, and the older short-clip nodes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from fractions import Fraction

import numpy as np
import psutil
import torch

import comfy.utils
import folder_paths

from . import export3d, folders, images, long_video, safety, video_io
from .auto3d import CLIP_FILE, MODES, SOD_FILE, STABILITY, model_path
from .fast_decoder import load_vae, why_not

LOG = logging.getLogger("h3_depth")
VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv", ".ts", ".m2ts", ".flv")
PACKING = {"4 (normal)": 4, "2 (sharper motion, ~1.9x time)": 2, "1 (sharpest motion, ~3.4x time)": 1,
           "auto (4 / 2 / 1 by motion)": 0}

folder_paths.add_model_folder_path("rowan_inpaint", os.path.join(folder_paths.models_dir, "rowan_inpaint"))
folder_paths.add_model_folder_path("h3_auto3d", os.path.join(folder_paths.models_dir, "h3_auto3d"))
_RESEARCH_INPAINT = ""


def _inpaint_choices():
    names = list(folder_paths.get_filename_list("rowan_inpaint"))
    if os.path.isfile(_RESEARCH_INPAINT):
        names.append(_RESEARCH_INPAINT)
    return names or ["Rowan_High-Depth_Inpaint_v1-Medium.pth (put it in models/rowan_inpaint)"]


def _inpaint_path(name):
    if name not in _inpaint_choices():                                  # only the models listed: no paths from a workflow
        raise FileNotFoundError(f"inpaint model '{name}' not found: put it in models/rowan_inpaint")
    if name == _RESEARCH_INPAINT:
        return name
    p = folder_paths.get_full_path("rowan_inpaint", name)
    if p is None:
        raise FileNotFoundError(f"inpaint model '{name}' not found: put it in models/rowan_inpaint")
    return p


def _list(kind, *alts):
    for k in (kind,) + alts:
        try:
            names = folder_paths.get_filename_list(k)
        except Exception:  # noqa: BLE001
            continue
        if names:
            return names
    return []


# the released pair (newest first); add each new release here
RELEASE_LORAS = ("minimax_h3_depth_d10_step40000", "minimax_h3_depth_d9_step3000")
RELEASE_HEADS = ("h3_depth_head_c_d10.", "h3_depth_head_c_d9_hard")
# the caption's conditioning ships in cond_cache/ for this encoder, so the text encoder itself is not needed
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
CACHED_CAPTION = "cached caption (no text encoder needed)"


def _depth_lora(name):
    """a depth LoRA from D8 on (D4-D7 used depth encodings these nodes no longer decode)"""
    m = re.search(r"h3_depth_d(\d)(\d*)", os.path.basename(name).lower())
    return m is not None and int(m.group(1)) >= 8 or (m is not None and m.group(1) == "1" and m.group(2) != "")


_KIND = {}  # path -> (mtime, metadata kind)


def _head_kind(name):
    from safetensors import safe_open
    try:
        path = folder_paths.get_full_path("depth_heads", name)
        m = os.path.getmtime(path)
        if path not in _KIND or _KIND[path][0] != m:
            with safe_open(path, "pt") as f:
                _KIND[path] = (m, (f.metadata() or {}).get("kind"))
        return _KIND[path][1]
    except Exception:  # noqa: BLE001
        return None


_UP2X = {}  # path -> (mtime, 2x head)


def _load_2x(path):
    from .head_2x import load_head_2x
    m = os.path.getmtime(path)
    if path not in _UP2X or _UP2X[path][0] != m:
        _UP2X[path] = (m, load_head_2x(path))
    return _UP2X[path][1]


def _pick(names, *prefer):
    for p in prefer:
        for n in names:
            if p in n:
                return n
    return names[0] if names else None


def _fmt_s(s):
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


class _Progress:
    """The node's progress bar, plus after each window a live preview (newest frame: RGB | depth) and a status line
    (% done, frames, window, last window's time, elapsed, rough time left)."""

    PREVIEW_W = 768                                                     # preview width, RGB and depth side by side

    def __init__(self, total, node_id=None):
        self.bar = comfy.utils.ProgressBar(max(1, total))
        self.node_id = node_id
        self.mark = None                       # (frames, elapsed) after window 1: the rate leaves out the model load

    def _text(self, text):
        if self.node_id is None:
            return
        try:
            from server import PromptServer
            PromptServer.instance.send_progress_text(text, self.node_id)
        except Exception:  # noqa: BLE001 - an older ComfyUI without progress text: the bar still works
            pass

    def _preview(self, rgb, depth):
        from PIL import Image
        d = (depth.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
        h, w = d.shape
        tw = self.PREVIEW_W // (2 if rgb is not None else 1)
        size = (tw, max(1, round(h * tw / w)))
        dimg = Image.fromarray(d, "L").convert("RGB").resize(size, Image.BILINEAR)
        if rgb is None:
            return dimg
        out = Image.new("RGB", (2 * size[0], size[1]))
        out.paste(Image.fromarray(rgb).convert("RGB").resize(size, Image.BILINEAR), (0, 0))
        out.paste(dimg, (size[0], 0))
        return out

    def __call__(self, i, n, info=None):
        n = max(1, n)
        if not info:
            self.bar.update_absolute(i, n)
            return
        if info.get("stage") == "2x":                                   # the 2x pass after the last window
            el = info.get("elapsed_s", 0.0)
            rate = i / el if i > 0 and el > 0 else 0.0
            left = "done" if i >= n else f"~{_fmt_s((n - i) / rate)} left" if rate > 0 else "estimating"
            self._text(f"2x pass: {100.0 * i / n:.0f} %  ·  {i} / {n} frames  ·  {left}\n"
                       f"total elapsed {_fmt_s(info.get('total_s', el))}")
            self.bar.update_absolute(i, n)
            return
        win, el, lw = info.get("window", 0), info.get("elapsed_s", 0.0), info.get("last_window_s")
        if win == 0:
            self.bar.update_absolute(i, n)
            self._text("Starting: window 1 (the first window also loads the model) ...")
            return
        pct = 100.0 * i / n
        if self.mark is None:
            self.mark = (i, el)
        f0, e0 = self.mark
        rate = (i - f0) / (el - e0) if i > f0 and el > e0 else (i / el if i > 0 and el > 0 else 0.0)
        left = "done" if info.get("done") else f"~{_fmt_s((n - i) / rate)} left" if rate > 0 else "estimating"
        self._text(f"{pct:.0f} %  ·  {i} / {n} frames  ·  window {win} done\n"
                   f"last window {_fmt_s(lw or 0)}  ·  elapsed {_fmt_s(el)}  ·  {left}")
        preview = None
        if info.get("depth") is not None:
            try:
                preview = ("JPEG", self._preview(info.get("rgb"), info["depth"]), self.PREVIEW_W)
            except Exception as e:  # noqa: BLE001 - never stop a run for a preview
                LOG.warning(f"H3 depth: live preview failed ({e})")
        self.bar.update_absolute(i, n, preview)


def _save_base(prefix, w, h):
    out_dir = folder_paths.get_output_directory()
    full, name, counter, sub, _ = folder_paths.get_save_image_path(prefix, out_dir, w, h)
    return os.path.join(full, f"{name}_{counter:05}"), sub


def _ui_video(paths, sub):
    vids = [{"filename": os.path.basename(p), "subfolder": sub, "type": "output"} for p in paths
            if p.lower().endswith((".mp4", ".webm"))]
    text = [os.path.basename(p) for p in paths]
    ui = {"text": text}
    if vids:
        ui |= {"images": vids, "animated": (True,)}
    elif len(paths) == 1 and paths[0].endswith(".png") and os.path.isfile(paths[0]):                       # a picture's result
        ui["images"] = [{"filename": os.path.basename(paths[0]), "subfolder": sub, "type": "output"}]
    return ui


# -------------------------------------------------------------------------------------------------------- loader
class H3DepthModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        unets = _list("diffusion_models", "unet")
        loras = [n for n in _list("loras") if _depth_lora(n)] or _list("loras")
        vaes = _list("vae")
        heads = [n for n in _list("depth_heads") if _head_kind(n) == "head_c"] \
            or ["(no head C file in models/depth_heads)"]
        heads2x = ["off"] + [n for n in _list("depth_heads") if _head_kind(n) == "head_2x"]
        clips = _list("text_encoders", "clip")
        if os.path.isfile(long_video.cond_cache_path(long_video.PROMPT, TEXT_ENCODER)):
            clips = [CACHED_CAPTION] + clips
        return {"required": {
            "unet_name": (unets, {"default": _pick(unets, "ref2va")}),
            "lora_name": (loras, {"default": _pick(loras, *RELEASE_LORAS, "h3_depth"),
                                  "tooltip": "The depth LoRA (D8 or later; default: the current release). Its latent "
                                             "continuity module is applied too."}),
            "vae_name": (vaes, {"default": _pick(vaes, "video_vae_fp16", "video_vae"),
                                "tooltip": "The stock MiniMax H3 video VAE (the depth head reads its decoder)."}),
            "depth_head": (heads, {"default": _pick(heads, *RELEASE_HEADS),
                                   "tooltip": "Token depth head (head C, models/depth_heads; default: the current "
                                              "release's). It "
                                              "decodes the depth from the model's own hidden states plus the VAE "
                                              "decoder: no 16 px grid. Use the head trained for the picked LoRA."}),
            "text_encoder": (clips, {"default": _pick(clips, CACHED_CAPTION, "qwen3vl", "minimax"),
                                     "tooltip": "The trained caption's conditioning. 'cached caption' uses the copy in "
                                                "cond_cache/ (no text encoder file needed); a text encoder is only "
                                                "loaded once, to make that cache."}),
            "depth_2x": (heads2x, {"default": "off",
                                   "tooltip": "2x depth head (models/depth_heads, h3_depth_head_2x_*): the depth video "
                                              "comes out at twice the processing size (long_side 1280 -> 2560), with "
                                              "detail from the source video read again at 2x. Use a source at least "
                                              "that big for real extra detail. off = the processing size."}),
        }, "optional": {
            "fast_decoder": ("BOOLEAN", {"default": True,
                                         "tooltip": "Runs the video decoder in INT8, about twice as fast with no visible "
                                                    "change. Falls back to the original where it can't run. Off = the "
                                                    "original fp16 decoder."}),
        }}

    RETURN_TYPES = ("H3_DEPTH_MODEL",)
    RETURN_NAMES = ("depth_model",)
    FUNCTION = "load"
    CATEGORY = "H3 depth"
    DESCRIPTION = "MiniMax H3 + depth LoRA + VAE + head C depth head, ready for H3 Video Depth (long)."

    def load(self, unet_name, lora_name, vae_name, depth_head, text_encoder, depth_2x="off", fast_decoder=False, keep=None):
        # keep: the pipe of the last load; the parts whose file has not changed are used again (H3 alone is 20 GB)
        import nodes
        import comfy.ldm.modules.attention as cattn
        from safetensors import safe_open

        from . import _LatentContinuity, _load_head
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        slow = why_not() if fast_decoder else "off"
        old = (keep or {}).get("names", {})
        same_model = old.get("unet") == unet_name and old.get("lora") == lora_name
        same_vae = old.get("vae") == vae_name and old.get("decoder") == ("fp16" if slow else "int8")
        for part, same in (("model", same_model), ("vae", same_vae)):
            if keep and not same:
                keep.pop(part, None)                                    # let go of the old one before loading the new
        if same_model:
            model = keep["model"]
        else:
            model = nodes.UNETLoader().load_unet(unet_name, "default")[0]
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora_name, 1.0)[0]
        fn = cattn.get_attention_function("comfy_kitchen_int8", None) \
            if hasattr(cattn, "get_attention_function") else None      # else ComfyUI's own attention
        if same_model:
            pass
        elif fn is not None and hasattr(model, "set_model_optimized_attention"):
            model = model.clone()
            model.set_model_optimized_attention(fn)
            LOG.info("H3 depth: using Comfy Kitchen int8 attention")
        else:
            LOG.warning("H3 depth: Comfy Kitchen int8 attention not available in this ComfyUI "
                        "(needs a comfy_kitchen build with attention support) - using ComfyUI's default "
                        "attention, about 2x slower")
        names = {"unet": unet_name, "lora": lora_name, "vae": vae_name, "head": depth_head}
        if slow:
            if fast_decoder:
                LOG.warning("H3 depth: fast decoder not used, %s", slow)
            vae = keep["vae"] if same_vae else nodes.VAELoader().load_vae(vae_name)[0]
        elif same_vae:
            vae = keep["vae"]
        else:
            vae = load_vae(folder_paths.get_full_path_or_raise("vae", vae_name))
        names["decoder"] = "fp16" if slow else "int8"               # own result cache entry
        with safe_open(lora_path, "pt") as f:
            sd = {k[len("h3_lcm."):]: f.get_tensor(k).float() for k in f.keys() if k.startswith("h3_lcm.")}
        lcm = None
        if sd:
            lcm = _LatentContinuity(sd["conv1.weight"].shape[0])
            lcm.load_state_dict(sd)
            lcm.eval().requires_grad_(False)
        head = _load_head(folder_paths.get_full_path_or_raise("depth_heads", depth_head))
        if getattr(head, "kind", None) != "head_c":
            raise ValueError(f"{depth_head} is not a head C token head")
        head.fast = not slow
        up2x = None
        if depth_2x and depth_2x != "off":
            up2x = _load_2x(folder_paths.get_full_path_or_raise("depth_heads", depth_2x))
            names["up2x"] = depth_2x                                    # own result cache entry
            LOG.info(f"H3 depth: 2x depth head {depth_2x} (step {up2x.step}) - depth written at 2x the processing size")
        cond = long_video.text_conditioning(long_video.PROMPT, TEXT_ENCODER if text_encoder == CACHED_CAPTION else text_encoder)
        return ({"model": model, "vae": vae, "lcm": lcm, "lcm_strength": 1.0, "head": head, "cond": cond,
                 "up2x": up2x, "names": names},)


# ---------------------------------------------------------------------------------------------------- load video
class H3LoadVideo:
    @classmethod
    def INPUT_TYPES(cls):
        d = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f.lower().endswith(VIDEO_EXT))
        return {"required": {
            "video": (files, {"video_upload": True}),
            "start_time": ("STRING", {"default": "0:00", "tooltip": "Where to start: m:ss, h:mm:ss or seconds "
                                                                   "(decimals allowed), e.g. 1:05.5 or 65.5."}),
            "end_time": ("STRING", {"default": "end", "tooltip": "Where to stop, same format as start_time. "
                                                               "'end' (or blank) = to the end of the video."}),
            "frame_rate": (["source", "24 (as trained)"], {"default": "source",
                           "tooltip": "24: frames are resampled to 24 fps like the training clips; the exports are "
                                      "24 fps. source: every frame, at the video's own rate."}),
        }, "optional": {
            "path_override": ("STRING", {"default": "", "tooltip": "A full path to a video (instead of the input "
                                                                   "folder), in a folder you have allowed."}),
        }}

    RETURN_TYPES = ("H3_VIDEO", "AUDIO")
    RETURN_NAMES = ("video", "audio")
    OUTPUT_TOOLTIPS = ("For H3 Video Depth (long).",
                       "The sound of the part between start_time and end_time, for any node that takes AUDIO. Empty when the video has none.")
    FUNCTION = "load"
    CATEGORY = "H3 depth"
    DESCRIPTION = ("A video for H3 Video Depth (long): read in pieces as needed, so any length works. H3 Save Depth and H3 Save 3D add "
                   "the sound by themselves; the audio output is for other nodes.")

    @staticmethod
    def _path(video, path_override=""):
        if path_override and path_override.strip():
            return folders.check(path_override)
        return folders.any_path(video)

    @staticmethod
    def _timecode(t, is_end=False):
        """'1:05.5' / '0:01:05.5' / '65.5' -> seconds. For the end: 'end', blank or 0 -> None (to the end)."""
        s = str(t).strip().lower()
        if is_end and s in ("", "end", "0", "0.0", "0:00"):
            return None
        if s == "":
            return 0.0
        parts = s.split(":")
        if len(parts) > 3:
            raise ValueError(f"time '{t}': use m:ss, h:mm:ss or seconds")
        try:
            v = 0.0
            for p in parts:
                v = v * 60 + float(p)
        except ValueError:
            raise ValueError(f"time '{t}': use m:ss, h:mm:ss or seconds (e.g. 1:05.5 or 65.5)") from None
        if not (0 <= v < float("inf")):  # also rejects nan / inf, which float() accepts
            raise ValueError(f"time '{t}' must be zero or more (m:ss, h:mm:ss or seconds)")
        return v

    @classmethod
    def _range(cls, start_time, end_time):
        start = cls._timecode(start_time)
        end = cls._timecode(end_time, is_end=True)
        if end is not None and end <= start:
            raise ValueError(f"end_time ({end_time}) must be after start_time ({start_time})")
        return start, end

    @staticmethod
    def _fmt(sec):
        m, s = divmod(sec, 60)
        h, m = divmod(int(m), 60)
        return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m}:{s:04.1f}"

    @classmethod
    def IS_CHANGED(cls, video, start_time, end_time, frame_rate, path_override=""):
        p = cls._path(video, path_override)
        return f"{p}|{os.path.getmtime(p) if os.path.isfile(p) else 0}|{start_time}|{end_time}|{frame_rate}"

    @classmethod
    def VALIDATE_INPUTS(cls, video, start_time="0:00", end_time="end", path_override="", **kw):
        if not (video or path_override.strip()):
            return "Pick or upload a video first."
        try:
            p = cls._path(video, path_override)
            if not (p.lower().endswith(VIDEO_EXT) or images.is_image(p)) or not os.path.isfile(p):
                return f"video not found: {p}"
            cls._range(start_time, end_time)
        except ValueError as e:
            return str(e)
        return True

    def load(self, video, start_time, end_time, frame_rate, path_override=""):
        path = self._path(video, path_override)
        if images.is_still(path):
            src = images.source(path)
            return {"ui": {"text": [f"{os.path.basename(path)}: {src['width']}x{src['height']}, a picture"]}, "result": (src, None)}
        info = video_io.probe(path)
        resample = frame_rate.startswith("24")
        fps = Fraction(24) if resample else info["fps"]
        start, end = self._range(start_time, end_time)
        if info["duration"] and start >= info["duration"]:
            raise ValueError(f"start_time {self._fmt(start)} is past the end of the video ({self._fmt(info['duration'])})")
        dur_left = max(0.0, info["duration"] - start) if info["duration"] else None
        dur = (end - start) if end is not None else dur_left
        if dur is not None and dur_left is not None:
            dur = min(dur, dur_left)
        est = int(round((dur or 0) * float(fps)))
        src = {"path": path, "width": info["width"], "height": info["height"], "fps": str(fps),
               "source_fps": str(info["fps"]), "resample": resample, "start": float(start),
               "duration": float(dur) if end is not None else None, "frames_est": est, "audio": info["audio"]}
        span = f"{self._fmt(start)} to {self._fmt(start + dur) if dur is not None else 'end'}"
        ui = {"text": [f"{os.path.basename(path)}: {info['width']}x{info['height']} {float(info['fps']):.3f} fps, "
                       f"{info['duration']:.1f} s{', audio' if info['audio'] else ''}; using {span}, "
                       f"~{est} frames at {float(fps):g} fps"]}
        if not (path_override and path_override.strip()):
            name, _ = folder_paths.annotated_filepath(video)
            sub, _, fn = name.replace("\\", "/").rpartition("/")
            ui |= {"images": [{"filename": fn, "subfolder": sub, "type": "input"}], "animated": (True,)}
        return {"ui": ui, "result": (src, video_io.Sound(path, float(start), dur) if info["audio"] else None)}


class H3LoadImage:
    @classmethod
    def INPUT_TYPES(cls):
        d = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and images.is_image(f))
        return {"required": {"image": (files, {"image_upload": True})},
                "optional": {"path_override": ("STRING", {"default": "", "tooltip": "A full path to a picture (instead of the input "
                                                                                    "folder), in a folder you have allowed."})}}

    RETURN_TYPES = ("H3_VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "load"
    CATEGORY = "H3 depth"
    DESCRIPTION = ("A picture for H3 Video Depth (long), in place of H3 Load Video. H3 Save Depth and H3 Save 3D then save pictures "
                   "(.png) too. The model is trained on video, so picture quality varies: for images only, a model made for images is a "
                   "better choice.")

    @classmethod
    def IS_CHANGED(cls, image, path_override=""):
        p = H3LoadVideo._path(image, path_override)
        return f"{p}|{os.path.getmtime(p) if os.path.isfile(p) else 0}"

    @classmethod
    def VALIDATE_INPUTS(cls, image, path_override=""):
        if not (image or path_override.strip()):
            return "Pick or upload a picture first."
        try:
            p = H3LoadVideo._path(image, path_override)
        except ValueError as e:
            return str(e)
        return True if images.is_image(p) and os.path.isfile(p) else f"picture not found: {p}"

    def load(self, image, path_override=""):
        path = H3LoadVideo._path(image, path_override)
        if not images.is_still(path):
            raise ValueError(f"{os.path.basename(path)} moves. Use H3 Load Video for it.")
        return (images.source(path),)


# ---------------------------------------------------------------------------------------------------- the depth
def _as_video(path):
    try:
        from comfy_api.input_impl import VideoFromFile
        return VideoFromFile(path)
    except ImportError:                                                 # an older ComfyUI; the other output still works
        return None


class H3VideoDepth:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "depth_model": ("H3_DEPTH_MODEL",),
            "video": ("H3_VIDEO",),
            "long_side": ("INT", {"default": 1280, "min": 256, "max": 2048, "step": 32,
                                  "tooltip": "Processing size, longest side (multiples of 32). 512 = the main training "
                                             "size (fast); 1024 to 1280 = sharper. With the loader's depth_2x head on, the "
                                             "depth video comes out at twice this."}),
            "window_frames": ("INT", {"default": 124, "min": 22, "max": 362, "step": 17,
                                      "tooltip": "Frames per window (17k+5: 90, 107, 124 ... 192). Longer = fewer "
                                                 "windows, more VRAM. Videos of any length are done window by window."}),
            "context": (["2 latents (5 frames)", "7 latents (22 frames)", "12 latents (39 frames)",
                         "17 latents (56 frames)"], {"default": "12 latents (39 frames)",
                         "tooltip": "How much of the previous window's latent tail starts the next window (kept as it "
                                    "was drawn, never redrawn or output twice). More = steadier across windows, slower."}),
            "handover": ("INT", {"default": 5, "min": 0, "max": 15,
                                 "tooltip": "Soft hand-over: the context's last N latents are held back, partly redrawn "
                                            "by the next window on a ramp (kept -> new) and output from there, so a "
                                            "window's own depth scale fades in instead of popping. 0 = hard context."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "frames_per_latent": (list(PACKING), {"default": "auto (4 / 2 / 1 by motion)",
                                  "tooltip": "The VAE packs about 4 frames into each latent, so small fast things (sparks, "
                                             "rain, debris) that move between those frames come out soft or go missing. "
                                             "2 or 1 lays fewer different frames into each latent (each repeated to "
                                             "fill it), so they stay sharp. Slower: 2 = ~1.9x the time, 1 = ~3.4x. "
                                             "auto picks per latent: 4 for still or mild motion, 2 for medium motion and "
                                             "pans, 1 for sparks, debris and fast or complex motion."}),
            "auto_sensitivity": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05,
                                 "tooltip": "auto only: higher = packs tighter more often (sharper, slower), lower = "
                                            "stays at 4 more (faster). The run's message shows how the frames were split."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("H3_DEPTH", "VIDEO")
    RETURN_NAMES = ("depth", "depth_video")
    OUTPUT_TOOLTIPS = ("For H3 Save Depth, H3 Save 3D and H3 Depth to Images.",
                       "The 16-bit depth as a normal ComfyUI video, without sound, for any node that takes VIDEO.")
    FUNCTION = "run"
    CATEGORY = "H3 depth"
    DESCRIPTION = ("Depth of a whole video with the H3 depth LoRA (1 step), window by window; each window starts with "
                   "the previous one's latent tail, so the depth carries on at the same scale with no seams. Keeps "
                   "only that tail in memory; the depth goes straight to a 16-bit master file.")

    def run(self, depth_model, video, long_side, window_frames, context, handover, seed, frames_per_latent="4 (normal)",
            auto_sensitivity=1.0, unique_id=None, progress=None):
        ctx = int(context.split()[0])
        per = PACKING[frames_per_latent]
        key = hashlib.sha1(json.dumps([video, long_side, window_frames, ctx, handover, seed, depth_model["names"]]
                                      + ([per] if per != 4 else []) + ([auto_sensitivity] if per == 0 else [])
                                      + ["ctxfix", "trained"],
                                      sort_keys=True, default=str).encode()).hexdigest()[:12]
        out_dir = os.path.join(folder_paths.get_temp_directory(), "h3_depth")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"depth16_{key}.mkv")
        bar = progress or _Progress(video.get("frames_est", 0), unique_id)
        res = long_video.run_depth(depth_model, video, long_side, window_frames, ctx, seed, out, progress=bar,
                                   blend=handover, per_latent=per, sensitivity=auto_sensitivity)
        t = res["timing"]
        used = res["packing"]["per_latent"]
        split = ", ".join(f"{100 * used[k] / max(1, sum(used.values())):.0f}% at {k}" for k in (4, 2, 1) if k in used)
        two = res.get("scale", 1) == 2
        msg = (("a picture, " if video.get("still") else f"{res['frames']} frames ") + f"{res['width']}x{res['height']}"
               + (f" (2x of {res['processing'][0]}x{res['processing'][1]})" if two else "")
               + f", {res['windows']} windows, {res['seconds']} s "
               f"(guide encode {t.get('encode_s', 0)} s, sampling {t.get('sample_s', 0)} s, decode {t.get('decode_s', 0)} s"
               + (f", incl. 2x" if two else "") + ")"
               + (f"; frames per latent: {split} ({res['packing']['cost']}x the frames)" if split else ""))
        return {"ui": {"text": [msg]}, "result": (res, _as_video(res["path"]))}


class H3DepthToImages:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "depth": ("H3_DEPTH",),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Off: near is bright. On: near is dark."}),
            "start_frame": ("INT", {"default": 0, "min": 0, "max": 10_000_000, "tooltip": "The first frame to give out."}),
            "max_frames": ("INT", {"default": 0, "min": 0, "max": 10_000_000,
                                   "tooltip": "0 = all of them. Images are held in memory: 100 frames at 1280 x 736 take 1.1 GB."}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "convert"
    CATEGORY = "H3 depth"
    DESCRIPTION = ("The depth as normal ComfyUI images, for any node that takes IMAGE: ControlNet, Video Combine, Save Image and so "
                   "on. Keeps the 16-bit steps.")

    def convert(self, depth, invert=False, start_frame=0, max_frames=0):
        w, h, total = depth["width"], depth["height"], depth["frames"]
        n = total - start_frame
        if n <= 0:
            raise ValueError(f"start_frame is {start_frame}, but the depth has {total} frames.")
        n = min(n, max_frames) if max_frames else n
        need, free = n * h * w * 12, psutil.virtual_memory().available
        if need > 0.9 * free:
            raise ValueError(f"{n} frames as images need {need / 1e9:.0f} GB of memory and {free / 1e9:.0f} GB is free. Set max_frames, "
                             "or use the depth_video output of H3 Video Depth.")
        out, got = torch.empty((n, h, w, 3), dtype=torch.float32), 0
        with export3d._depth_reader(depth) as r:
            for i in range(start_frame + n):
                d = r.read()
                if d is None:
                    break
                if i >= start_frame:
                    f = torch.from_numpy(d.astype(np.float32)) / 65535.0
                    out[got] = (1.0 - f if invert else f)[..., None]
                    got += 1
        if not got:
            raise RuntimeError("The depth file has no frames.")
        return (out[:got], float(Fraction(depth["fps"])))


# ------------------------------------------------------------------------------------------------------ the saves
class H3SaveDepth:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "depth": ("H3_DEPTH",),
            "format": (["depth 16-bit (FFV1 .mkv)", "depth 16-bit PNG frames", "depth preview (8-bit .mp4)",
                        "compare (RGB | depth .mp4)"], {"default": "depth 16-bit (FFV1 .mkv)"}),
            "filename_prefix": ("STRING", {"default": "H3_depth/depth"}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Near = dark instead of near = bright."}),
            "audio": ("BOOLEAN", {"default": True, "tooltip": "Copy the source's audio in (not for PNG frames)."}),
            "debug_overlay": ("BOOLEAN", {"default": False,
                              "tooltip": "compare only: on the depth half, a bar coloured by frames per latent (green 4, "
                                         "amber 2, red 1, blue = the grid's 1-frame latent) with the window number, "
                                         "and a timeline of the whole video's packing and windows at the bottom."}),
        }}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "H3 depth"
    DESCRIPTION = "Save the depth: lossless 16-bit, an 8-bit preview, or RGB | depth side by side. With audio."

    def save(self, depth, format, filename_prefix, invert, audio, debug_overlay=False):
        kind = {"depth 16-bit (FFV1 .mkv)": "ffv1", "depth 16-bit PNG frames": "png16",
                "depth preview (8-bit .mp4)": "preview", "compare (RGB | depth .mp4)": "compare"}[format]
        base, sub = _save_base(filename_prefix, depth["width"], depth["height"])
        files = export3d.save_depth(depth, kind, base, invert, audio, progress=_Progress(depth["frames"]),
                                    debug=("latents",) if debug_overlay else ())
        return {"ui": _ui_video(files, sub)}


class H3Save3D:
    @classmethod
    def INPUT_TYPES(cls):
        inp = _inpaint_choices()
        return {"required": {
            "depth": ("H3_DEPTH",),
            "output": (["stereo (stretch fill)", "stereo (Rowan inpaint)"],
                       {"default": "stereo (Rowan inpaint)"}),
            "layout": (["Cross-eyed (RLF)", "Parallel (LRF)"], {"default": "Cross-eyed (RLF)",
                       "tooltip": "Stereo only. Cross-eyed: right eye's view on the left."}),
            "strength": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 40.0, "step": 0.1,
                                   "tooltip": "Depth range as % of each eye's width (Crossview: 0-15). With "
                                              "auto_strength on: what a medium shot gets."}),
            "convergence": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Depth on the screen plane: 0 = far, 1 = near. With auto_convergence on it "
                                                 "moves the subject: below 0.5 in front of the screen, above behind."}),
            "smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1,
                                    "tooltip": "Depth smoothing, px at the depth's own size (softens noisy edges)."}),
            "edge_fix_x": ("INT", {"default": 2, "min": 0, "max": 12,
                                   "tooltip": "Edge-aware dilation: grows the near side of depth edges over the object's "
                                              "colour fringe (px at 1920 wide), horizontal."}),
            "edge_fix_y": ("INT", {"default": 2, "min": 0, "max": 12, "tooltip": "... vertical."}),
            "dilate_out": ("INT", {"default": 1, "min": 0, "max": 16,
                                   "tooltip": "Grow near objects at their edges by N px (at 1920 wide)."}),
            "dilate_in": ("INT", {"default": 0, "min": 0, "max": 16, "tooltip": "Shrink them by N px."}),
            "output_long_side": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 2,
                                         "tooltip": "Longest side of each eye. 1920 makes a 3840x2160 video into "
                                                    "1920x1080, which is much quicker. Never made bigger than the "
                                                    "video. 0 = the video's own size."}),
            "inpaint_model": (inp, {"default": inp[0]}),
            "inpaint_size": ("INT", {"default": 1280, "min": 256, "max": 4096, "step": 32,
                                     "tooltip": "The inpainting network runs with each eye's longest side at most this."}),
            "crf": ("INT", {"default": 16, "min": 0, "max": 40, "tooltip": "H.264 quality (lower = better, bigger)."}),
            "filename_prefix": ("STRING", {"default": "H3_3D/3d"}),
            "audio": ("BOOLEAN", {"default": True}),
        }, "optional": {                                                # added at the end: older workflows still load
            "auto_strength": ("BOOLEAN", {"default": False,
                                          "tooltip": "3D strength per shot from how close it is: wide shots less, "
                                                     "close-ups more. Needs the two auto 3D models."}),
            "strength_min": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.5,
                                       "tooltip": "auto_strength: what a wide shot gets."}),
            "strength_max": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 30.0, "step": 0.5,
                                       "tooltip": "auto_strength: what a close-up gets."}),
            "auto_convergence": ("BOOLEAN", {"default": False,
                                             "tooltip": "Finds the subject in each shot and puts it on the screen. Needs "
                                                        "the two auto 3D models."}),
            "auto_mode": (list(MODES), {"default": MODES[0],
                                        "tooltip": "How the auto values change: follow = with the shot; per shot = one "
                                                   "value from cut to cut; never jumps = smooth over cuts too."}),
            "auto_stability": (list(STABILITY), {"default": "medium",
                                                 "tooltip": "Higher = calmer auto values, slower to react."}),
            "edge_guard": ("BOOLEAN", {"default": False,
                                       "tooltip": "auto_convergence keeps what touches the sides behind the screen."}),
            "show_strength": ("BOOLEAN", {"default": False, "tooltip": "Writes the strength on the video, to check it."}),
            "show_convergence": ("BOOLEAN", {"default": False, "tooltip": "Writes the convergence on the video, to check it."}),
            "show_focus": ("BOOLEAN", {"default": False, "tooltip": "Tints the subject that was found red, to check it."}),
        }}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "H3 depth"

    @classmethod
    def VALIDATE_INPUTS(cls, auto_strength=False, auto_convergence=False):    # before the depth is made, not after it
        try:
            if auto_strength or auto_convergence:
                model_path(CLIP_FILE), model_path(SOD_FILE)
        except FileNotFoundError as e:
            return str(e)
        return True

    DESCRIPTION = ("Stereo 3D from the 16-bit depth, stretched or inpainted with Rowan's model. Edge-aware dilation for clean disocclusions. With audio.")

    def save(self, depth, output, layout, strength, convergence, smoothing, edge_fix_x, edge_fix_y, dilate_out, dilate_in, output_long_side, inpaint_model, inpaint_size, crf,
             filename_prefix, audio, auto_strength=False, strength_min=1.0, strength_max=8.0, auto_convergence=False,
             auto_mode=MODES[0], auto_stability="medium", edge_guard=False, show_strength=False, show_convergence=False,
             show_focus=False):
        mode = {"stereo (stretch fill)": "stretch", "stereo (Rowan inpaint)": "inpaint"}[output]
        w, h = export3d.output_size(depth["source"], output_long_side)
        inpaint = _inpaint_path(inpaint_model) if mode == "inpaint" else None
        auto = {}
        if auto_strength or auto_convergence:
            auto = export3d.pick_auto(export3d.analyse_auto3d(
                depth, _Progress(depth["frames"]), lo=strength_min, typical=strength, hi=strength_max, convergence=convergence,
                mode=auto_mode, stability=auto_stability, guard=edge_guard), auto_strength, auto_convergence)
        debug = {k for k, on in (("strength", show_strength), ("convergence", show_convergence), ("focus", show_focus)) if on}
        base, sub = _save_base(filename_prefix, w, h)
        files = export3d.save_3d(
            depth, mode, base, cross_eyed=layout.startswith("Cross"), strength=strength, convergence=convergence,
            smooth=smoothing, edge_x=edge_fix_x,
            edge_y=edge_fix_y, dilate_out=dilate_out, dilate_in=dilate_in, long_side=output_long_side,
            inpaint_path=inpaint, inpaint_size=inpaint_size,
            crf=crf, use_audio=audio, progress=_Progress(depth["frames"]), auto=auto, debug=debug)
        return {"ui": _ui_video(files, sub)}


NODE_CLASS_MAPPINGS = {"H3DepthModelLoader": H3DepthModelLoader, "H3LoadVideo": H3LoadVideo, "H3LoadImage": H3LoadImage,
                       "H3VideoDepth": H3VideoDepth, "H3DepthToImages": H3DepthToImages, "H3SaveDepthVideo": H3SaveDepth, "H3Save3D": H3Save3D}
NODE_DISPLAY_NAME_MAPPINGS = {"H3DepthModelLoader": "H3 Depth Model Loader", "H3LoadVideo": "H3 Load Video",
                              "H3LoadImage": "H3 Load Image",
                              "H3VideoDepth": "H3 Video Depth (long)", "H3DepthToImages": "H3 Depth to Images", "H3SaveDepthVideo": "H3 Save Depth",
                              "H3Save3D": "H3 Save 3D"}
