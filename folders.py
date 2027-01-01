"""The folders H3Depth may use: ComfyUI's own input, output and temp folders, and those the user has allowed.

A folder can only be allowed by a person at this computer: allow() opens the system's own folder window (pick_folder.py)
and takes what is picked there. No web request, workflow or web page can name a folder to allow. The list is in ComfyUI's
user/__h3depth folder, which ComfyUI keeps away from its web routes; on a computer without a screen it can be edited by
hand: {"folders": ["/data/videos"]}.

check() is called before anything on disk is looked at. Links are followed first, so a link inside an allowed folder
doesn't lead out of it, and the answer for a folder that isn't allowed doesn't tell whether something is there."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading

import folder_paths

from . import safety

LOG = logging.getLogger("h3_depth")
_OPEN = threading.Lock()                                                # one folder window at a time
_WRITE = threading.Lock()


class NotAllowed(ValueError):
    pass


def _file() -> str:
    return os.path.join(folder_paths.get_user_directory(), "__h3depth", "folders.json")


def _real(p: str) -> str:
    p = os.path.realpath(p)
    return os.path.normcase(p[4:] if p.startswith("\\\\?\\") and p[5:6] == ":" else p)


def _within(p: str, root: str) -> bool:
    try:
        return os.path.commonpath([p, root]) == root
    except ValueError:                                                  # different drives
        return False


def allowed() -> list[str]:
    """the folders the user has allowed"""
    try:
        with open(_file(), encoding="utf-8") as f:
            got = json.load(f)["folders"]
        return [os.path.abspath(p) for p in got if isinstance(p, str) and os.path.isabs(p)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as e:
        LOG.warning("[H3 depth] can't read %s: %s", _file(), e)
        return []


def own() -> list[str]:
    return [os.path.abspath(f()) for f in (folder_paths.get_input_directory, folder_paths.get_output_directory,
                                           folder_paths.get_temp_directory)]


def ok(p: str) -> bool:
    real = _real(p)
    return any(_within(real, _real(r)) for r in own() + allowed())


def check(p) -> str:
    """a full path the pack may use, cleaned up; otherwise NotAllowed"""
    p = safety.local_path(p)
    if not ok(p):
        raise NotAllowed(f"H3Depth isn't allowed to use this folder yet: {p}. Press Allow a folder in the H3Depth app or on the "
                         "H3 Load Video node, and pick it or a folder above it.")
    return p


def stays(e: os.DirEntry) -> bool:
    """a file of an allowed folder, not a link to a file somewhere else"""
    return not e.is_symlink() or ok(e.path)


def any_path(p) -> str:
    """what a user or a workflow gives: a full path, or a name in ComfyUI's folders such as clip.mp4 or sub/clip.mp4 [output]"""
    p = str(p).strip().strip('"').strip()
    return check(p if os.path.isabs(p) or p.startswith(("\\\\", "//")) else safety.comfy_file(p))


def _save(paths: list[str]) -> None:
    os.makedirs(os.path.dirname(_file()), exist_ok=True)
    part = _file() + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump({"folders": paths}, f, ensure_ascii=False, indent=1)
    os.replace(part, _file())


def forget(p: str) -> None:
    with _WRITE:
        _save([x for x in allowed() if os.path.normcase(x) != os.path.normcase(os.path.abspath(str(p)))])


def _window(start: str) -> str:
    """the system's folder window -> the picked folder, or "" """
    title = "Allow H3Depth to use this folder and everything in it"
    start = start if start and os.path.isdir(start) else ""
    if sys.platform == "win32":
        cmd = [sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pick_folder.py"), title, start]
    elif sys.platform == "darwin":
        cmd = ["osascript", "-e", f'POSIX path of (choose folder with prompt "{title}")']
    elif shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", "--directory", f"--title={title}", *([f"--filename={start}/"] if start else [])]
    elif shutil.which("kdialog"):
        cmd = ["kdialog", "--title", title, "--getexistingdirectory", start or os.path.expanduser("~")]
    else:
        raise ValueError(f"No folder window on this system. Add the folder to {_file()} by hand: {{\"folders\": [\"/your/folder\"]}}")
    r = subprocess.run(cmd, capture_output=True, timeout=900, creationflags=0x08000000 if sys.platform == "win32" else 0)
    if r.returncode > 1:                                                # 1: closed without picking
        raise ValueError("The folder window didn't open: " + r.stderr.decode("utf-8", "replace").strip()[-200:])
    return r.stdout.decode("utf-8", "replace").strip("\r\n")


def allow(start: str = "") -> str | None:
    """ask the person at this computer for a folder; start is only where the window opens"""
    if not _OPEN.acquire(blocking=False):
        raise ValueError("The folder window is already open. It may be behind the browser.")
    try:
        p = _window(start)
    except subprocess.TimeoutExpired:
        return None
    finally:
        _OPEN.release()
    if not p:
        return None
    p = safety.local_path(p)
    if not os.path.isdir(p):
        raise ValueError(f"Folder not found: {p}")
    with _WRITE:
        have = allowed()
        if not any(_within(_real(p), _real(x)) for x in have):
            _save([x for x in have if not _within(_real(x), _real(p))] + [p])      # a folder takes the place of the ones in it
    LOG.info("[H3 depth] allowed folder: %s", p)
    return p
