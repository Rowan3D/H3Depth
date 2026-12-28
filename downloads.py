"""The model files H3Depth needs: which are missing, where they come from and where they go. Nothing is downloaded until
the user clicks. Only the files listed here can be fetched. A download goes to <file>.h3part, continues where it stopped,
and only becomes the real file once its size and SHA-256 are right."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.request

import folder_paths

from .auto3d import CLIP_FILE, SOD_FILE

LOG = logging.getLogger("h3_depth")
_H3 = "https://huggingface.co/Comfy-Org/MiniMax-H3"
_OWN = "https://huggingface.co/Rowan3D/H3Depth"
_SOD = "https://github.com/nagadomi/nunif/releases"
_CLIP = "https://github.com/mlfoundations/open_clip/releases"

# for: run = always needed, auto / x2 / inpaint = only with that feature on.
# has: which installed file names count as this model. sha: the full SHA-256, or its start where only that is published.
FILES = {
    "h3": {"title": "MiniMax H3", "for": "run", "folder": "diffusion_models", "has": r"ref2va",
           "name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "size": 20970379616,
           "sha": "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
           "url": f"{_H3}/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
           "page": f"{_H3}/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"},
    "vae": {"title": "MiniMax H3 video VAE", "for": "run", "folder": "vae", "has": r"h3_video_vae",
            "name": "minimax_h3_video_vae_fp16.safetensors", "size": 5207808496,
            "sha": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
            "url": f"{_H3}/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors",
            "page": f"{_H3}/blob/main/vae/minimax_h3_video_vae_fp16.safetensors"},
    "lora": {"title": "H3Depth LoRA", "for": "run", "folder": "loras", "has": r"h3_depth_d(?:[89]|\d\d)",
             "name": "minimax_h3_depth_d10_step40000.safetensors", "size": 1192944008,
             "sha": "df36a1b3f5cd39c8415459486012c55a8ffa4f34d1f991312f2e624db1bcf51f",
             "url": f"{_OWN}/resolve/main/loras/minimax_h3_depth_d10_step40000.safetensors",
             "page": f"{_OWN}/blob/main/loras/minimax_h3_depth_d10_step40000.safetensors"},
    "head": {"title": "H3Depth head", "for": "run", "folder": "depth_heads", "has": r"h3_depth_head_c_",
             "name": "h3_depth_head_c_d10.safetensors", "size": 150158196,
             "sha": "208941ff0c0b49f79ebc1b42c024dc545c53f8231e70b7e61b07d24b39425986",
             "url": f"{_OWN}/resolve/main/depth_heads/h3_depth_head_c_d10.safetensors",
             "page": f"{_OWN}/blob/main/depth_heads/h3_depth_head_c_d10.safetensors"},
    "head2x": {"title": "H3Depth 2x head", "for": "x2", "folder": "depth_heads", "has": r"h3_depth_head_2x",
               "name": "h3_depth_head_2x_d10.safetensors", "size": 3282356,
               "sha": "3d273288f8915ca93cd9d18b21004bb9734973d81e6323ff96204c96ed7ab530",
               "url": f"{_OWN}/resolve/main/depth_heads/h3_depth_head_2x_d10.safetensors",
               "page": f"{_OWN}/blob/main/depth_heads/h3_depth_head_2x_d10.safetensors"},
    "inpaint": {"title": "3D inpaint model", "for": "inpaint", "folder": "rowan_inpaint", "has": r".",
                "name": "Rowan_High-Depth_Inpaint_v1-Medium.pth", "size": 85379303,
                "sha": "5742bfe3aeac9d789a091426cca8e26eee46d32ea46a0c3c4c47f71b9e3528ce",
                "url": f"{_OWN}/resolve/main/inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth",
                "page": f"{_OWN}/blob/main/inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth"},
    "sod": {"title": "Subject finder (iw3)", "for": "auto", "folder": "h3_auto3d", "has": re.escape(SOD_FILE), "name": SOD_FILE,
            "size": 4843951, "sha": "aa2a5b590c9458ff32d595ad2414cbbef0a7f52afd2fc0b51d2ef8b0606f043c",
            "url": f"{_SOD}/download/0.0.0/iw3_sod_v1_20260125.pth", "page": f"{_SOD}/tag/0.0.0"},
    "clip": {"title": "Shot size rater (OpenCLIP)", "for": "auto", "folder": "h3_auto3d", "has": re.escape(CLIP_FILE),
             "name": CLIP_FILE, "size": 605159845, "sha": "46683a32",
             "url": f"{_CLIP}/download/v0.2-weights/vit_b_32-quickgelu-laion400m_e32-46683a32.pt",
             "page": f"{_CLIP}/tag/v0.2-weights"},
}
_JOBS: dict = {}                                                         # key -> state shown on the page
_STOPS: dict = {}
_LOCK = threading.Lock()


def _folder(f):
    try:
        paths = folder_paths.get_folder_paths(f["folder"])
    except KeyError:
        paths = []
    same = [p for p in paths if os.path.basename(os.path.normpath(p)) == f["folder"]]      # not the old models/unet
    return os.path.normpath((same or paths or [os.path.join(folder_paths.models_dir, f["folder"])])[0])


def missing(f) -> bool:
    if f["folder"] == "rowan_inpaint":                                  # a copy elsewhere that the nodes already use
        from .nodes_video import _RESEARCH_INPAINT, _inpaint_choices
        if _RESEARCH_INPAINT and _inpaint_choices()[0] == _RESEARCH_INPAINT:
            return False
    try:
        names = folder_paths.get_filename_list(f["folder"])
    except KeyError:
        names = []
    return not any(re.search(f["has"], os.path.basename(n), re.I) for n in names)


def state() -> list[dict]:
    """the missing files and those being fetched"""
    out = []
    for k, f in FILES.items():
        j = _JOBS.get(k)
        if missing(f) or (j and j["state"] == "running"):
            part = os.path.join(_folder(f), f["name"] + ".h3part")
            out.append({"key": k, "title": f["title"], "for": f["for"], "name": f["name"], "folder": _folder(f),
                        "size": f.get("size"), "page": f.get("page"), "can": "url" in f,
                        "have": os.path.getsize(part) if os.path.isfile(part) else 0, **(j or {"state": "missing"})})
    return out


def _tell(key, **kw):
    _JOBS[key].update(kw)
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("h3depth.download", {"key": key, **_JOBS[key]})
    except Exception:  # noqa: BLE001 - only the page's progress
        pass


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _fetch(key, f, part, stop):
    """-> SHA-256 of the finished part file"""
    size, sha = f["size"], hashlib.sha256()
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have:                                                            # continue: the first piece counts for the check too
        _tell(key, stage="Checking what is there")
        with open(part, "rb") as fh:
            while b := fh.read(1 << 22):
                if stop.is_set():
                    return None
                sha.update(b)
    t0, first, told, tries = time.monotonic(), have, 0.0, 0
    while have < size:
        try:
            req = urllib.request.Request(f["url"], headers={"User-Agent": "Mozilla/5.0", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=30, context=_context()) as r, open(part, "ab" if have else "wb") as fh:
                if have and r.status != 206:                             # the server starts over: so do we
                    fh.truncate(0)
                    have, sha, t0, first = 0, hashlib.sha256(), time.monotonic(), 0
                while b := r.read(1 << 20):
                    if stop.is_set():
                        return None
                    fh.write(b)
                    sha.update(b)
                    have += len(b)
                    tries = 0
                    now = time.monotonic()
                    if now - told > 0.5:
                        told = now
                        rate = (have - first) / max(now - t0, 0.5)
                        _tell(key, stage="Downloading", have=have, left_s=round((size - have) / max(rate, 1)), rate=round(rate))
                    if have > size:
                        raise ValueError("The file on the server has changed. Use the download page instead.")
            if have < size:
                raise ConnectionError("the connection closed early")
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise ValueError(f"The server answered {e.code}. Try the download page instead.") from e
            tries += 1
        except (OSError, urllib.error.URLError) as e:
            if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                raise ValueError("The drive is full.") from e
            tries += 1
            LOG.warning("[H3 depth] download of %s: %s (try %d)", f["name"], e, tries)
        if tries > 5:
            raise ValueError("The connection keeps failing. Click Download to continue where it stopped.")
        if tries:
            _tell(key, stage="Connecting again")
            if stop.wait(2 ** tries):
                return None
    return sha.hexdigest()


def _convert_clip(src, dst):
    """OpenCLIP's file holds text and image model; only the image half is used"""
    import torch
    sd = torch.load(src, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    vis = {k.removeprefix("module.")[len("visual."):]: v.half() for k, v in sd.items()
           if k.removeprefix("module.").startswith("visual.")}
    if not vis:
        raise ValueError("The downloaded file holds no image model.")
    torch.save(vis, dst)


def _run(key, f, stop):
    folder = _folder(f)
    dst = os.path.join(folder, f["name"])
    part = dst + ".h3part"
    try:
        os.makedirs(folder, exist_ok=True)
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        need = f["size"] - have + (1 << 30)
        if shutil.disk_usage(folder).free < need:
            raise ValueError(f"Not enough space on {os.path.splitdrive(folder)[0] or folder}: {need / 1e9:.0f} GB needed.")
        sha = _fetch(key, f, part, stop)
        if sha is None:
            return _tell(key, state="missing", stage="")
        if not sha.startswith(f["sha"]):
            os.remove(part)
            raise ValueError("The file arrived damaged and was removed. Please try again.")
        if key == "clip":
            _tell(key, stage="Preparing")
            _convert_clip(part, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
            os.remove(part)
        else:
            os.replace(part, dst)
        LOG.info("[H3 depth] downloaded %s", dst)
        _tell(key, state="done", stage="", have=f["size"])
    except Exception as e:  # noqa: BLE001 - shown on the page
        LOG.warning("[H3 depth] download of %s failed: %s", f["name"], e)
        _tell(key, state="failed", stage="", error=str(e) if isinstance(e, ValueError) else f"Couldn't save it: {getattr(e, 'strerror', None) or e}")


def start(key):
    f = FILES[key]
    if "url" not in f:
        raise ValueError(f"{f['title']} can't be downloaded yet.")
    with _LOCK:
        if (j := _JOBS.get(key)) and j["state"] == "running":
            return
        stop = threading.Event()
        _JOBS[key] = {"state": "running", "stage": "Connecting", "error": "", "left_s": None}
        _STOPS[key] = stop
        threading.Thread(target=_run, args=(key, f, stop), daemon=True, name=f"h3depth-{key}").start()


def cancel(key):
    if key in _STOPS:
        _STOPS[key].set()
