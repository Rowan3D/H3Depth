"""H3Depth app node (12-25): the whole depth workflow in one node, made for ComfyUI's App Mode. Pictures work too (12-29, images.py).

Takes any number of videos (one path per line; a folder stands for all videos in it), does them one after another and
saves the picked outputs in ComfyUI's output folder, next to each video, or in a folder of choice. The panel
(web/h3depth.js) shows its settings; every setting is also a normal widget, so the node works through the API too.
The panel queues one job per video; a job with several videos (API) goes through them here, and one bad video does
not stop the rest. The work itself is done by the modular nodes in nodes_video.py."""
from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import sys
import time
import uuid
from collections import OrderedDict

import comfy.model_management as mm
import folder_paths

from . import export3d, folders, images, safety, video_io
from .auto3d import CLIP_FILE, MODES, SOD_FILE, STABILITY, model_path
from .long_video import processing_size
from .nodes_video import (CACHED_CAPTION, RELEASE_HEADS, RELEASE_LORAS, VIDEO_EXT, H3DepthModelLoader, H3LoadVideo,
                          H3VideoDepth, _depth_lora, _fmt_s, _head_kind, _inpaint_choices, _inpaint_path, _list,
                          _load_2x, _pick, _Progress)

LOG = logging.getLogger("h3_depth")
TAG = "H3depth"                                                       # <video>_H3depth_001_<what>.<ext>
OWN_OUTPUT = re.compile(rf"_{TAG}_\d{{3,}}_", re.I)                   # our own files: never taken as input videos
SAVE_TO = ["ComfyUI output", "next to the video", "another folder"]
MOTION = {"auto": 0, "normal": 4, "high": 2, "max": 1}
STEREO = {"off": None, "inpainted": "inpaint", "stretched": "stretch"}
CONTEXT = ["2 latents (5 frames)", "7 latents (22 frames)", "12 latents (39 frames)", "17 latents (56 frames)"]


def is_video(name: str) -> bool:
    return name.lower().endswith(VIDEO_EXT) and not OWN_OUTPUT.search(name) and not name.startswith(".")


def is_media(name: str) -> bool:
    """a video or a picture, but not one of our own results"""
    return is_video(name) or (images.is_image(name) and not OWN_OUTPUT.search(name) and not name.startswith("."))


def natural(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def folder_videos(folder: str) -> list[str]:
    """the videos directly in a folder, in natural order (clip2 before clip10), without our own outputs. A folder without videos
    stands for its pictures: next to videos, pictures are mostly covers and stills of them"""
    with os.scandir(folder) as it:
        names = [e.name for e in it if e.is_file() and is_media(e.name) and folders.stays(e)]
    names = [n for n in names if is_video(n)] or names
    return [os.path.join(folder, n) for n in sorted(names, key=natural)]


def expand(source: str) -> list[tuple]:
    """one path per line -> (video file, start, end); folders become their videos; duplicates dropped. A line can carry
    its own part of the video after tabs: path<TAB>start<TAB>end. Without it start and end are None (= the node's).
    A line that starts with "# " is a video that is not ticked in the panel: it is skipped."""
    out, seen = [], set()
    for line in str(source).splitlines():
        if line.startswith("# "):
            continue
        p, start, end = (line.split("\t") + [None, None])[:3]
        p = p.strip().strip('"').strip()
        if not p:
            continue
        p = folders.any_path(p)
        if os.path.isdir(p):
            files = folder_videos(p)
            if not files:
                raise ValueError(f"No videos or pictures in {p}")
        elif os.path.isfile(p):
            if not p.lower().endswith(VIDEO_EXT) and not images.is_image(p):
                raise ValueError(f"Not a video or picture: {os.path.basename(p)}")
            files = [p]
        else:
            raise FileNotFoundError(f"Not found: {p}")
        for f in files:
            k = (os.path.normcase(f), start, end)
            if k not in seen:
                seen.add(k)
                out.append((f, start, end))
    return out


def out_dir(video: str, save_to: str, output_folder: str, custom_folder: str) -> str:
    if save_to == "next to the video":
        return folders.check(os.path.dirname(os.path.abspath(video)))
    if save_to == "another folder":
        d = custom_folder.strip().strip('"').strip()
        if not os.path.isabs(d):
            raise ValueError("Pick a folder to save in, such as D:\\Depth")
        return folders.check(d)
    root = os.path.abspath(folder_paths.get_output_directory())
    d = os.path.abspath(os.path.join(root, output_folder.strip().strip("/\\") or "H3_depth"))
    if os.path.splitdrive(root)[0].lower() != os.path.splitdrive(d)[0].lower() or os.path.commonpath([root, d]) != root:
        raise ValueError("output_folder must be inside ComfyUI's output folder")
    return folders.check(d)


def _writable(d: str) -> None:
    try:
        os.makedirs(d, exist_ok=True)
        t = os.path.join(d, f".h3depth_{uuid.uuid4().hex}")
        with open(t, "wb"):
            pass
        os.remove(t)
    except OSError as e:
        raise PermissionError(f"Can't save in {d} ({e.strerror or e}). Pick another place.") from e


def _next_base(d: str, video: str) -> str:
    """<d>/<video name>_H3depth_NNN, the first number no file there uses yet: nothing is ever overwritten"""
    stem = os.path.splitext(os.path.basename(video))[0]
    pre = os.path.normcase(f"{stem}_{TAG}_")
    used = [int(m.group(1)) for n in os.listdir(d) if os.path.normcase(n).startswith(pre)
            and (m := re.match(r"(\d+)", n[len(pre):]))]
    return os.path.join(d, f"{stem}_{TAG}_{max(used, default=0) + 1:03d}")


def _view_item(path: str) -> dict:
    """a ComfyUI result entry; a file outside ComfyUI's output folder is linked (or copied) into its temp folder,
    since ComfyUI only shows files from its own folders"""
    root = os.path.abspath(folder_paths.get_output_directory())
    p = os.path.abspath(path)
    if os.path.normcase(p).startswith(os.path.normcase(root) + os.sep):
        sub = os.path.relpath(os.path.dirname(p), root).replace("\\", "/")
        return {"filename": os.path.basename(p), "subfolder": "" if sub == "." else sub, "type": "output"}
    sub = f"h3_depth/view/{uuid.uuid4().hex[:8]}"
    d = os.path.join(folder_paths.get_temp_directory(), sub)
    os.makedirs(d, exist_ok=True)
    link = os.path.join(d, os.path.basename(p))
    try:
        os.link(p, link)
    except OSError:                                                     # another drive: a copy
        shutil.copyfile(p, link)
    return {"filename": os.path.basename(p), "subfolder": sub, "type": "temp"}


_RUNS: OrderedDict = OrderedDict()                                      # path -> its last news, for a page that is opened again


def runs() -> list[dict]:
    """the last news about every video since ComfyUI started, with its age in seconds"""
    now = time.monotonic()
    return [{**{k: v for k, v in r.items() if k != "_at"}, "age": now - r["_at"]} for r in list(_RUNS.values())]


def _send(event: dict) -> None:
    old = _RUNS.pop(event["path"], {})
    if event["state"] == "running" and old.get("state") != "running":   # a new run; the last results stay to watch
        old = {k: old[k] for k in ("view", "files") if k in old}
    if event["state"] in ("done", "failed", "cancelled"):
        event["ended"] = time.time()
    _RUNS[event["path"]] = {**old, **event, "_at": time.monotonic()}
    while len(_RUNS) > 300:
        _RUNS.popitem(last=False)
    try:
        from . import stats
        stats.watch()                                                   # the charts keep going without the page
        from server import PromptServer
        PromptServer.instance.send_sync("h3depth.status", event)
    except Exception:  # noqa: BLE001 - the panel's status only
        pass


class _Awake:
    """keeps Windows from going to sleep during a run (work on the graphics card alone doesn't); the screen may turn off"""

    def _set(self, flags):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))

    def __enter__(self):
        self._set(0x80000001)                                           # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

    def __exit__(self, *_):
        self._set(0x80000000)


# seconds per million pixels of one frame on an RTX 4080: only for the time left until a step has been timed here
COST = {"Loading the models": 10.0, "Depth": 0.7, "2x pass": 0.1, "Measuring the shots": 0.01, "Saving depth": 0.005, "Saving 8-bit depth": 0.02,
        "Saving frames": 0.05, "Saving side by side": 0.02, "Saving depth video": 0.02, "Making 3D": 0.015,
        "Making 3D, inpainted": 0.035}
_TIMED: dict = {}                                                       # the same, as measured since ComfyUI started


class _Run:
    """One video's way through its steps: what is done, how long each took, and the time left for all of it."""

    def __init__(self, info: dict, steps: list[tuple[str, float]], frames: int, about: dict, motion: float):
        """steps: (name, how much work: million pixels x frames); about: what the panel lists under Details;
        motion: how much more work than normal the depth step's figure already holds"""
        self.info, self.about, self.frames, self.motion = info, about, frames, motion
        self.steps = [{"name": n, "work": w, "state": "waiting", "seconds": None} for n, w in steps]
        self.t0, self.t1, self.now, self.more = time.perf_counter(), 0.0, None, {}
        self.sent = 0.0

    def begin(self, name: str) -> None:
        if self.now and self.now["name"] == name:
            return
        self.end()
        self.now = next(s for s in self.steps if s["name"] == name)
        self.now["state"], self.t1 = "running", time.perf_counter()
        self.send(0, 1, force=True)

    def end(self) -> None:
        s = self.now
        if s:
            s["state"], s["seconds"] = "done", time.perf_counter() - self.t1
            if s["work"] > 0:
                _TIMED[s["name"]] = s["seconds"] / s["work"]
        self.now = None

    def guess(self, s: dict) -> float:
        """seconds for a step that has no speed of its own yet"""
        if s["name"] in _TIMED:
            return s["work"] * _TIMED[s["name"]]
        seen = [_TIMED[k] / COST[k] for k in ("Depth",) if k in _TIMED]
        return s["work"] * COST[s["name"]] * (seen[0] if seen else 1.0)

    def send(self, done: int, total: int, left: float | None = None, force: bool = False) -> None:
        """left: seconds for the current step; None = from what such a step usually takes"""
        now = time.perf_counter()
        if not force and now - self.sent < 0.4 and done < total:
            return
        self.sent = now
        if left is None:
            left = max(0.0, self.guess(self.now) - (now - self.t1))
        left += sum(self.guess(s) for s in self.steps if s["state"] == "waiting")
        _send({**self.info, "state": "running", "stage": self.now["name"], "done": done, "total": max(1, total), "left_s": left,
               "elapsed_s": now - self.t0, "step_s": now - self.t1, "steps": self.list(), "frames": self.frames, "about": self.about, **self.more})

    def list(self) -> list[dict]:
        return [{k: s[k] for k in ("name", "state", "seconds")} for s in self.steps]


class _AppProgress(_Progress):
    """the node's progress and live preview, plus the run's status for the panel"""

    def __init__(self, total, node_id, run: _Run, stage: str):
        super().__init__(total, node_id)
        self.run, self.at, self.rate, self.told = run, (0, 1), None, 0.0
        run.begin(stage)

    def phase(self, what: str, part: int, parts: int, packed: float | None) -> None:
        """inside the depth step: what is being done to which part; packed: the extra work fast motion turned out to be"""
        if packed:
            step = self.run.now
            step["frames"] = step.get("frames", step["work"] / self.run.motion)
            step["work"] = step["frames"] * packed
        self.run.more = {**self.run.more, "phase": what, "part": part, "parts": parts}
        i, n = self.at
        left = None if self.rate is None else max(0.0, (n - i) * self.rate - (time.perf_counter() - self.told))
        self.run.send(i, n, left, force=True)

    def __call__(self, i, n, info=None):
        first = self.mark
        super().__call__(i, n, info)
        run, now = self.run, time.perf_counter()
        self.at = (i, max(1, n))
        if info and info.get("stage") == "2x":
            run.more = {k: v for k, v in run.more.items() if k not in ("phase", "part", "parts")}
            run.begin("2x pass")
            run.send(i, n, (n - i) * info["elapsed_s"] / i if i else None)
        elif info and "window" in info:
            if not info["window"]:
                return
            el, (f0, e0) = info["elapsed_s"], first or (0, 0.0)          # the first part also loads the model
            self.rate, self.told = (el - e0) / max(1, i - f0), now
            run.more = {**run.more, "last_s": info["last_window_s"], "parts": info["parts"], "timing": info["timing"],
                        "used": info["used"], "fps": 1 / max(self.rate, 1e-6)}
            run.send(i, n, (n - i) * self.rate, force=True)
        else:
            el = now - run.t1
            run.more = {"fps": i / el, **{k: v for k, v in run.more.items() if k in ("timing", "used")}} if i and el > 0 else run.more
            run.send(i, n, (n - i) * el / i if i and el > 1 else None)


class H3DepthApp:
    @classmethod
    def INPUT_TYPES(cls):
        unets, loras = _list("diffusion_models", "unet"), _list("loras")
        loras = [n for n in loras if _depth_lora(n)] or loras
        vaes = _list("vae")
        heads = [n for n in _list("depth_heads") if _head_kind(n) == "head_c"]
        inp = _inpaint_choices()
        adv = {"advanced": True}
        return {"required": {
            "source": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False,
                                  "tooltip": "Videos, one full path per line, in ComfyUI's folders or folders you have allowed. A folder means every video in it. To "
                                             "use part of one video: path, tab, start, tab, end."}),
            "start_time": ("STRING", {"default": "0:00", "tooltip": "Where to start in each video: m:ss or seconds."}),
            "end_time": ("STRING", {"default": "end", "tooltip": "Where to stop: m:ss, seconds, or 'end'."}),
            "long_side": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32,
                                  "tooltip": "Processing size, longest side."}),
            "window_frames": ("INT", {"default": 124, "min": 22, "max": 362, "step": 17,
                                      "tooltip": "Frames done at once (17k+5). Lower it if you run out of memory."}),
            "motion_detail": (list(MOTION), {"default": "auto",
                              "tooltip": "Sharpness of small fast things such as sparks and rain. auto decides from the "
                                         "motion; high takes ~1.9x and max ~3.4x the time of normal."}),
            "depth_2x": ("BOOLEAN", {"default": False, "tooltip": "Depth at twice the processing size (an extra pass)."}),
            "save_depth": ("BOOLEAN", {"default": True, "tooltip": "Lossless 16-bit depth (.mkv)."}),
            "save_compare": ("BOOLEAN", {"default": True, "tooltip": "The video and its depth side by side (.mp4)."}),
            "save_preview": ("BOOLEAN", {"default": False, "tooltip": "8-bit depth video that plays anywhere (.mp4)."}),
            "save_png": ("BOOLEAN", {"default": False, "tooltip": "A folder of 16-bit PNG frames."}),
            "stereo": (list(STEREO), {"default": "inpainted",
                       "tooltip": "3D video: inpainted fills the uncovered edges with the inpaint model; stretched is "
                                  "faster."}),
            "stereo_layout": (["cross-eyed", "parallel"], {"default": "cross-eyed"}),
            "strength": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 40.0, "step": 0.1,
                                   "tooltip": "3D depth range, % of each eye's width."}),
            "convergence": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Which depth sits on the screen: 0 = far, 1 = near."}),
            "save_to": (SAVE_TO, {"default": SAVE_TO[0]}),
            "output_folder": ("STRING", {"default": "H3_depth", "tooltip": "Folder inside ComfyUI's output folder."}),
            "custom_folder": ("STRING", {"default": "", "tooltip": "Full path of a folder you have allowed, for 'another folder'."}),
            "frame_rate": (["source", "24 (as trained)"], {"default": "source", **adv}),
            "audio": ("BOOLEAN", {"default": True, "tooltip": "Copy the video's sound into the results.", **adv}),
            "invert": ("BOOLEAN", {"default": False, "tooltip": "Near = dark in the depth files.", **adv}),
            "debug_overlay": ("BOOLEAN", {"default": False, "tooltip": "Side by side: show windows and packing.", **adv}),
            "context": (CONTEXT, {"default": CONTEXT[1], **adv}),
            "handover": ("INT", {"default": 5, "min": 0, "max": 15, **adv}),
            "auto_sensitivity": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05, **adv}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF, "control_after_generate": False, **adv}),
            "smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1, **adv}),
            "edge_fix": ("INT", {"default": 2, "min": 0, "max": 12, **adv}),
            "grow_near": ("INT", {"default": 1, "min": 0, "max": 16, **adv}),
            "stereo_long_side": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 2, **adv}),
            "inpaint_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32, **adv}),
            "crf": ("INT", {"default": 16, "min": 0, "max": 40, **adv}),
            "unet_name": (unets, {"default": _pick(unets, "h3_ref2va", "ref2va"), **adv}),
            "lora_name": (loras, {"default": _pick(loras, *RELEASE_LORAS, "h3_depth"), **adv}),
            "vae_name": (vaes, {"default": _pick(vaes, "h3_video_vae_fp16", "h3_video_vae", "video_vae"), **adv}),
            "depth_head": (heads, {"default": _pick(heads, *RELEASE_HEADS), **adv}),
            "inpaint_model": (inp, {"default": inp[0], **adv}),
            "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32, **adv,
                              "tooltip": "Exact processing size, both in steps of 32 (stretches a video of another "
                                         "shape). 0 = the video's own shape at long_side."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32, **adv}),
            "auto_strength": ("BOOLEAN", {"default": True, **adv,
                                          "tooltip": "3D strength per shot from how close it is: wide shots less, "
                                                     "close-ups more. Strength is then what a medium shot gets."}),
            "strength_min": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.5, **adv}),
            "strength_max": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 30.0, "step": 0.5, **adv}),
            "auto_convergence": ("BOOLEAN", {"default": True, **adv,
                                             "tooltip": "Finds the subject and puts it on the screen. Convergence then "
                                                        "moves it: below 0.5 in front of the screen, above behind."}),
            "auto_mode": (list(MODES), {"default": MODES[0], **adv}),
            "auto_stability": (list(STABILITY), {"default": "medium", **adv}),
            "edge_guard": ("BOOLEAN", {"default": False, **adv,
                                       "tooltip": "Auto convergence keeps what touches the sides behind the screen."}),
            "show_strength": ("BOOLEAN", {"default": False, **adv}),
            "show_convergence": ("BOOLEAN", {"default": False, **adv}),
            "show_focus": ("BOOLEAN", {"default": False, **adv}),
            "fast_decoder": ("BOOLEAN", {"default": True, **adv,
                                         "tooltip": "Runs the video decoder in INT8. Off = the original fp16."}),
            "max_side": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 2, **adv,
                                 "tooltip": "Size limit: bigger videos are worked on and saved with at most this longest "
                                            "side. 1920 makes 3840x2160 into 1920x1080. 0 = no limit."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "H3 depth"
    DESCRIPTION = "H3Depth: depth and 3D from one video or a whole folder. Open the workflow in App Mode for the panel."

    def __init__(self):
        self.model = None                                               # (names, pipe): kept between jobs

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")                                             # Run always runs

    @classmethod
    def VALIDATE_INPUTS(cls, source):                                   # only source: ComfyUI repeats the message for
        try:                                                            # every input named here. The rest: see _one
            if not expand(source):
                return "Tick a video or picture to run it." if str(source).strip() else "Add a video, a picture or a folder first."
        except Exception as e:  # noqa: BLE001 - shown to the user
            return str(e)
        return True

    def _pipe(self, unet_name, lora_name, vae_name, depth_head, depth_2x, fast_decoder):
        key = (unet_name, lora_name, vae_name, depth_head, fast_decoder)
        if self.model is None or self.model[0] != key:
            keep = self.model[1] if self.model else None
            self.model = None
            self.model = (key, H3DepthModelLoader().load(unet_name, lora_name, vae_name, depth_head, CACHED_CAPTION,
                                                         fast_decoder=fast_decoder, keep=keep)[0])
        pipe = dict(self.model[1])
        if depth_2x:
            heads = [n for n in _list("depth_heads") if _head_kind(n) == "head_2x"]
            if not heads:
                raise FileNotFoundError("2x depth: put h3_depth_head_2x_d10.safetensors in models/depth_heads")
            name = _pick(heads, "h3_depth_head_2x_d10")
            pipe["up2x"] = _load_2x(folder_paths.get_full_path_or_raise("depth_heads", name))
            pipe["names"] = {**pipe["names"], "up2x": name}
        return pipe

    def run(self, source, unique_id=None, **kw):
        files = expand(source)
        if not files:
            raise ValueError("Add a video, a picture or a folder first.")
        items, failed = [], []
        for i, (f, start, end) in enumerate(files):
            info = {"path": f, "index": i, "count": len(files), "node": unique_id}
            t0 = time.perf_counter()
            try:
                part = {} if start is None else {"start_time": start, "end_time": end or "end"}
                with _Awake():
                    made, frames, steps = self._one(f, info, unique_id, **{**kw, **part})
            except mm.InterruptProcessingException:
                _send({**info, "state": "cancelled"})
                raise
            except Exception as e:  # noqa: BLE001 - one bad video must not stop the others
                _send({**info, "state": "failed", "error": str(e)[:400]})
                if len(files) == 1:
                    raise
                LOG.exception("[H3 depth] %s failed; going on with the next video", os.path.basename(f))
                failed.append(f"{os.path.basename(f)}: {e}")
                continue
            sec = time.perf_counter() - t0
            LOG.info("[H3 depth] %d / %d done: %s in %s", i + 1, len(files), os.path.basename(f), _fmt_s(sec))
            _send({**info, "state": "done", "files": made["files"], "view": made["view"], "seconds": round(sec, 1),
                   "frames": frames, "steps": steps, "folder": os.path.dirname(made["files"][0])})
            items += made["view"]
        if failed and not items:
            raise RuntimeError("Every file failed:\n" + "\n".join(failed))
        if failed:
            LOG.warning("[H3 depth] %d of %d files failed:\n%s", len(failed), len(files), "\n".join(failed))
        _moving = any(not images.is_image(x["filename"]) for x in items)
        return {"ui": {"images": items, **({"animated": (True,)} if _moving else {})}}

    def _one(self, path, info, uid, *, start_time, end_time, long_side, window_frames, motion_detail, depth_2x, save_depth,
             save_compare, save_preview, save_png, stereo, stereo_layout, strength, convergence, save_to, output_folder,
             custom_folder, frame_rate, audio, invert, debug_overlay, context, handover, auto_sensitivity, seed, smoothing,
             edge_fix, grow_near, stereo_long_side, inpaint_size, crf, unet_name, lora_name, vae_name, depth_head,
             inpaint_model, width=0, height=0, auto_strength=False, strength_min=1.0, strength_max=8.0,
             auto_convergence=False, auto_mode=MODES[0], auto_stability="medium", edge_guard=False, show_strength=False,
             show_convergence=False, show_focus=False, fast_decoder=True, max_side=0):
        if not (save_depth or save_compare or save_preview or save_png or STEREO[stereo]):
            raise ValueError("Nothing to save: turn on at least one output.")
        d = out_dir(path, save_to, output_folder, custom_folder)
        _writable(d)                                                    # everything that can be wrong is checked first
        inpaint = _inpaint_path(inpaint_model) if STEREO[stereo] == "inpaint" else None    # missing: say so now, not
        wants_auto = bool(STEREO[stereo]) and (auto_strength or auto_convergence)
        if wants_auto:
            model_path(CLIP_FILE), model_path(SOD_FILE)
        debug = {k for k, on in (("latents", debug_overlay), ("strength", show_strength and STEREO[stereo]),
                                 ("convergence", show_convergence and STEREO[stereo]), ("focus", show_focus and STEREO[stereo])) if on}
        video = H3LoadVideo().load("", start_time, end_time, frame_rate, path_override=path)["result"][0]    # at the end
        if max_side:                                                    # the readers scale while decoding
            max_side = max(256, max_side)
            long_side, stereo_long_side = min(long_side, max_side), min(stereo_long_side or max_side, max_side)
            s = min(1.0, max_side / max(width, height, 1))
            width, height = width * s, height * s
        if width and height:
            video["size"] = [max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)]
        W, H = video.get("size") or processing_size(video["width"], video["height"], long_side)
        still = bool(video.get("still"))
        if still:                                                       # nothing moves; 22 frames are the shortest clip the model takes
            motion_detail, debug_overlay, save_depth, save_png = "normal", False, save_depth or save_png, False
            debug.discard("latents")
        n, cost = max(1, video.get("frames_est", 0)), 22 if still else {"high": 1.9, "max": 3.4, "auto": 1.3}.get(motion_detail, 1)
        size, (w3, h3) = W * H / 1e6 * n, export3d.output_size(video, stereo_long_side)
        same = self.model is not None and self.model[0] == (unet_name, lora_name, vae_name, depth_head, fast_decoder)
        out = size * (4 if depth_2x else 1)
        three = "Making 3D, inpainted" if inpaint else "Making 3D"
        run = _Run(info, [(k, work) for k, work, on in (
            ("Loading the models", 0 if same else 1, True), ("Depth", size * cost, True), ("2x pass", out, depth_2x),
            ("Measuring the shots", n, wants_auto), ("Saving depth", out, save_depth), ("Saving frames", out, save_png),
            ("Saving side by side", out, save_compare),
            ("Saving 8-bit depth" if still else "Saving depth video", out, save_preview or not (still or save_compare or STEREO[stereo])),
            (three, w3 * h3 / 1e6 * n, STEREO[stereo])) if on], n,
            {"size": [W, H], "scale": 2 if depth_2x else 1, "still": still, "window": window_frames, "overlap": _frames_of(context),
             "motion": motion_detail, "three": [w3, h3] if STEREO[stereo] else None, "folder": d, "free": shutil.disk_usage(d).free}, cost)
        run.begin("Loading the models")
        pipe = self._pipe(unet_name, lora_name, vae_name, depth_head, depth_2x, fast_decoder)
        packing = next(k for k, v in _packing().items() if v == MOTION[motion_detail])
        depth = H3VideoDepth().run(pipe, video, long_side, window_frames, context, handover, seed, packing,
                                   auto_sensitivity, unique_id=uid,
                                   progress=_AppProgress(video.get("frames_est", 0), uid, run, "Depth"))["result"][0]
        base = _next_base(d, path)
        files, view = [], []

        def bar(stage):
            return _AppProgress(depth["frames"], uid, run, stage)

        try:
            auto = {}
            if wants_auto:
                r = export3d.analyse_auto3d(depth, bar("Measuring the shots"), lo=strength_min, typical=strength, hi=strength_max,
                                            convergence=convergence, mode=auto_mode, stability=auto_stability, guard=edge_guard)
                auto = export3d.pick_auto(r, auto_strength, auto_convergence)
            if save_depth:
                files += export3d.save_depth(depth, "ffv1", base + "_depth", invert, audio, progress=bar("Saving depth"))
            if save_png:
                files += export3d.save_depth(depth, "png16", base + "_depth_png", invert, audio, progress=bar("Saving frames"))
            if save_compare:
                view += export3d.save_depth(depth, "compare", base + "_compare", invert, audio,
                                            progress=bar("Saving side by side"), debug=debug,
                                            stereo=export3d.StereoDebug(debug, auto, strength, convergence, depth["height"]))
            if save_preview:
                view += export3d.save_depth(depth, "preview", base + "_depth", invert, audio,
                                            progress=bar("Saving 8-bit depth" if still else "Saving depth video"))
            if STEREO[stereo]:
                view += export3d.save_3d(
                    depth, STEREO[stereo], base, cross_eyed=stereo_layout == "cross-eyed", strength=strength,
                    convergence=convergence, smooth=smoothing, edge_x=edge_fix, edge_y=edge_fix, dilate_out=grow_near,
                    dilate_in=0, long_side=stereo_long_side, inpaint_path=inpaint, inpaint_size=inpaint_size, crf=crf,
                    use_audio=audio, progress=bar(three), sidecar=False, auto=auto, debug=debug)
            files += view
            shown = view = view or (files[:1] if still else [])          # a picture's 16-bit depth can be shown as it is
            if not shown:                                               # only .mkv / PNG picked: still show something
                t = os.path.join(folder_paths.get_temp_directory(), "h3_depth", f"view_{uuid.uuid4().hex[:8]}")
                shown = export3d.save_depth(depth, "preview", t, invert, audio, progress=bar("Saving depth video"))
                tmp = [{"filename": os.path.basename(shown[0]), "subfolder": "h3_depth", "type": "temp"}]
            items = [_view_item(p) for p in view] if view else tmp
        except BaseException:
            video_io.abort_open_writers()                               # cancelled or failed: no half files left behind
            pre = os.path.basename(base) + "_"
            for n in os.listdir(d):
                if n.startswith(pre):
                    p = os.path.join(d, n)
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
            raise
        finally:
            try:
                os.remove(depth["path"])                                # the temp master; the saved copy is bit-exact
            except OSError:
                pass
        run.end()
        return {"files": files, "view": items}, depth["frames"], run.list()


def _frames_of(context: str) -> int:
    return int(re.search(r"\((\d+) frames", context)[1])


def _packing():
    from .nodes_video import PACKING
    return PACKING
