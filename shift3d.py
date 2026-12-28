"""The 3D monitor button: Owl3D's glasses-free "Shift" monitor (Windows).

Owl3D's own app does the 3D: its SBS Mode takes whatever is on the Shift, the left half for the left eye and the right half
for the right, stretches each half over the whole screen and follows the viewer's eyes. So two things happen here:
  - a browser window of its own fills the Shift (web/shift.html) and draws the video that is selected in the app, each eye
    fitted into its half with the right shape, so a tall or square video gets black bars instead of being stretched;
  - owl3d.ps1 presses Start / Stop on the app's SBS Mode page, with the format set to half side by side meanwhile. The 3D
    engine only starts through that app; when it wasn't open, it runs without showing its window and is closed after."""
from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.parse

import psutil

import folder_paths

from . import safety

LOG = logging.getLogger("h3_depth")
NAME = "Owl3D Shift"                                                    # how the monitor names itself (EDID)
ENGINE = "display-mirror.exe"                                           # runs while Owl3D shows 3D
FORMAT = "Half side-by-side"
HERE = os.path.dirname(os.path.abspath(__file__))
# waits until ComfyUI is gone, however it was closed, then runs the rest of its arguments
GUARD = """import ctypes, subprocess, sys
k = ctypes.WinDLL("kernel32"); k.OpenProcess.restype = ctypes.c_void_p
h = k.OpenProcess(0x100000, False, int(sys.argv[1]))
if h: k.WaitForSingleObject(ctypes.c_void_p(h), 0xFFFFFFFF)
subprocess.run(sys.argv[2:], creationflags=subprocess.CREATE_NO_WINDOW)"""
# starts that and ends at once, so the guard is no child of ComfyUI and isn't ended along with it
DETACH = """import subprocess, sys
print(subprocess.Popen([sys.executable, "-c", *sys.argv[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW).pid)"""
_LOCK = threading.Lock()
_on: dict | None = None                                                 # {"window", "engine", "was", "seen"}
_owed = ""                                                              # the user's own format, when 3D ended before it was put back
_show: dict = {}                                                        # what the app has selected


# ------------------------------------------------------------------------------------------------ the monitor
def _edid_name(device_id: str) -> str:
    r"""the monitor's own name; device_id: \\?\DISPLAY#RTK2700#5&5edb70d&1&UID4352#{...}"""
    import winreg
    part = device_id.split("#")
    if len(part) < 3:
        return ""
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\DISPLAY\{part[1]}\{part[2]}"
                                                       r"\Device Parameters") as k:
            e = winreg.QueryValueEx(k, "EDID")[0]
    except OSError:
        return ""
    for i in range(54, 126, 18):
        if e[i:i + 4] == b"\0\0\0\xfc":
            return e[i + 5:i + 18].decode("ascii", "replace").strip()
    return ""


def monitor() -> tuple[int, int, int, int] | None:
    """left, top, right, bottom of the Shift in real pixels, or None when it is not connected"""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes as w

    class Device(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("name", w.WCHAR * 32), ("text", w.WCHAR * 128), ("flags", w.DWORD),
                    ("id", w.WCHAR * 128), ("key", w.WCHAR * 128)]

    class Info(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("all", w.RECT), ("work", w.RECT), ("flags", w.DWORD), ("name", w.WCHAR * 32)]
    u = ctypes.WinDLL("user32")                                         # own copy: argtypes stay ours
    u.SetThreadDpiAwarenessContext.argtypes, u.SetThreadDpiAwarenessContext.restype = [ctypes.c_void_p], ctypes.c_void_p
    proc = ctypes.WINFUNCTYPE(w.BOOL, w.HMONITOR, w.HDC, ctypes.POINTER(w.RECT), w.LPARAM)
    u.EnumDisplayMonitors.argtypes = [w.HDC, ctypes.c_void_p, proc, w.LPARAM]
    u.GetMonitorInfoW.argtypes = [w.HMONITOR, ctypes.c_void_p]
    u.EnumDisplayDevicesW.argtypes = [w.LPCWSTR, w.DWORD, ctypes.c_void_p, w.DWORD]
    found = []

    def one(h, _dc, _r, _p):
        i, d = Info(cb=ctypes.sizeof(Info)), Device(cb=ctypes.sizeof(Device))
        if u.GetMonitorInfoW(h, ctypes.byref(i)) and u.EnumDisplayDevicesW(i.name, 0, ctypes.byref(d), 1) \
                and NAME.lower() in _edid_name(d.id).lower():
            found.append((i.all.left, i.all.top, i.all.right, i.all.bottom))
        return True
    was = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))           # real pixels, not scaled ones
    try:
        u.EnumDisplayMonitors(None, None, proc(one), 0)
    finally:
        if was:
            u.SetThreadDpiAwarenessContext(was)
    return found[0] if found else None


# ------------------------------------------------------------------------------------------------ Owl3D
def _app() -> str:
    p = os.path.join(os.environ.get("LOCALAPPDATA", ""), "owl3d-desktop-app", "Owl3D.exe")
    return p if os.path.isfile(p) else ""


def _command(do: str, fmt: str) -> list[str]:
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
            os.path.join(HERE, "owl3d.ps1"), "-Do", do, "-App", _app(), "-Format", fmt]


def _press(do: str, fmt: str) -> dict:
    r = subprocess.run(_command(do, fmt), capture_output=True, timeout=150, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        return json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except (IndexError, ValueError):
        LOG.warning("[H3 depth] owl3d.ps1: %s", r.stderr.decode(errors="replace")[-500:])
        return {"ok": False, "error": "Couldn't reach the Owl3D app."}


def _engine() -> int | None:
    return next((p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == ENGINE), None)


# ------------------------------------------------------------------------------------------------ our window on it
def _browser() -> str:
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            f = os.path.join(os.environ.get(base, ""), p)
            if os.path.isfile(f):
                return f
    raise RuntimeError("Microsoft Edge or Google Chrome is needed for the picture on the 3D monitor.")


def _open_window(url: str, box) -> psutil.Process:
    home = os.path.join(folder_paths.get_temp_directory(), "h3_depth", f"shift_{os.getpid()}")
    p = subprocess.Popen([_browser(), f"--app={url}", f"--user-data-dir={home}", "--no-first-run", "--no-default-browser-check",
                          "--disable-sync", "--disable-extensions", f"--window-position={box[0]},{box[1]}", "--start-fullscreen",
                          "--autoplay-policy=no-user-gesture-required", "--disable-background-timer-throttling",
                          "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                          "--disable-features=CalculateNativeWinOcclusion,Translate,msImplicitSignin"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return psutil.Process(p.pid)


def _start_guard(fmt: str) -> psutil.Process | None:
    r = subprocess.run([sys.executable, "-c", DETACH, GUARD, str(os.getpid()), *_command("stop", fmt)],
                       capture_output=True, text=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        return psutil.Process(int(r.stdout))
    except (ValueError, psutil.NoSuchProcess):
        LOG.warning("[H3 depth] 3D won't end by itself if ComfyUI is closed: %s", r.stderr[-300:])
        return None


def _end(p: psutil.Process | None) -> None:
    if p is None:
        return
    try:
        for q in [*p.children(recursive=True), p]:
            try:
                q.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass


# ------------------------------------------------------------------------------------------------ on / off
def turn_on(url: str) -> None:
    global _on, _owed
    with _LOCK:
        if _on:
            return
        box = monitor()
        if box is None:
            raise RuntimeError("The Owl3D Shift isn't connected.")
        if not _app():
            raise RuntimeError("The Owl3D app isn't installed.")
        win = _open_window(url, box)
        try:
            r = _press("start", FORMAT)
            if not r.get("ok"):
                raise RuntimeError(r.get("error") or "Owl3D didn't start SBS Mode.")
        except BaseException:
            _end(win)
            raise
        guard = _start_guard(_owed or r.get("was") or "")
        _on = {"window": win, "guard": guard, "engine": r["engine"], "was": _owed or r.get("was") or "", "seen": time.monotonic()}
        _owed = ""


def turn_off() -> None:
    global _on
    with _LOCK:
        if not _on:
            return
        r = _press("stop", _on["was"])
        _end(_on["guard"])
        _end(_on["window"])
        _on = None
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or "Owl3D didn't stop.")


def state() -> dict:
    """for the button; also notices when 3D was ended in Owl3D (hold ESC) or our window was closed"""
    global _on, _owed
    if _on and not _LOCK.locked():
        with _LOCK:
            if _on:
                if not psutil.pid_exists(_on["engine"]):
                    _on["engine"] = _engine() or 0                      # Owl3D may restart it by itself
                now = time.monotonic()
                if _on["engine"]:
                    _on["seen"] = now
                if now - _on["seen"] > 4 or not _on["window"].is_running():
                    _press("stop", _on["was"])                          # also closes Owl3D if it runs unseen
                    _end(_on["guard"])
                    _end(_on["window"])                        # Owl3D only changes the format while it runs:
                    _on, _owed = None, "" if _on["engine"] else _on["was"]      # put back the next time
    return {"here": _on is not None or (bool(_app()) and monitor() is not None), "on": _on is not None}


def show(what: dict | None = None) -> dict:
    """the video selected in the app: {url, eyes, t, playing, sent}"""
    global _show
    if what is not None:
        url = str(what.get("url") or "")
        u = urllib.parse.urlsplit(url)                                  # a video of this ComfyUI, never of another site
        if url and ((u.scheme or u.netloc) and not (u.scheme in ("http", "https") and safety.loopback(u.hostname))
                    or "\\" in url or not u.path.endswith(("/h3depth/video", "/view"))):
            raise ValueError("Not a video of this app")
        _show = {"url": url, "eyes": what.get("eyes") if what.get("eyes") in ("parallel", "cross-eyed") else None,
                 "t": float(what.get("t") or 0), "playing": bool(what.get("playing")), "sent": float(what.get("sent") or 0)}
    return _show


@atexit.register
def _bye() -> None:
    if _on:                                                             # the guard ends 3D
        _end(_on["window"])
