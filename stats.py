"""Live numbers about the computer for the app's Progress panel: graphics card (NVIDIA's own library, comes with the
driver), video memory, memory and processor. Everything here works without admin rights; what a computer can't tell is None."""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections import deque

import psutil
import torch

import comfy.model_management as mm

LOG = logging.getLogger("h3_depth")
_LOCK = threading.Lock()
IDLE = 600                                                              # seconds without a page or a run: stop reading
_past: deque = deque(maxlen=125)                                        # one reading a second, a little over two minutes
_asked = 0.0
_thread: threading.Thread | None = None
_busy = None                                                            # (all time, idle time) at the last reading
_card = None                                                            # (library, card), or False when there is none


class _Load(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _open():
    """the card ComfyUI works on"""
    dev = mm.get_torch_device()
    if dev.type != "cuda":
        return False
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        if lib.nvmlInit_v2():
            return False
        h = ctypes.c_void_p()
        uid = getattr(torch.cuda.get_device_properties(dev), "uuid", None)      # the order can differ from torch's
        if uid is None or lib.nvmlDeviceGetHandleByUUID(f"GPU-{uid}".encode(), ctypes.byref(h)):
            if lib.nvmlDeviceGetHandleByIndex_v2(dev.index or 0, ctypes.byref(h)):
                return False
        return lib, h
    except (OSError, AttributeError) as e:                              # not an NVIDIA card
        LOG.info("[H3 depth] no graphics card numbers: %s", e)
        return False


def _gpu() -> dict:
    global _card
    dev = mm.get_torch_device()
    out = {"gpu": None, "temp": None, "power": None, "power_max": None, "vram": None, "vram_total": None}
    if _card is None:
        _card = _open()
    if _card:
        lib, h = _card
        load, mem, n = _Load(), _Memory(), ctypes.c_uint()
        if not lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(load)):
            out["gpu"] = load.gpu
        if not lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(n)):
            out["temp"] = n.value
        if not lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(n)):
            out["power"] = n.value / 1000
        if not lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(n)):
            out["power_max"] = n.value / 1000
        if not lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem)):
            out["vram"], out["vram_total"] = mem.used, mem.total
    elif dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        out["vram"], out["vram_total"] = total - free, total
    out["gpu_name"] = torch.cuda.get_device_name(dev) if dev.type == "cuda" else None
    return out


def _cpu() -> float | None:
    """load since the last reading (psutil.cpu_percent remembers that per thread, and these come from any thread)"""
    global _busy
    t = psutil.cpu_times()
    now = (t.user + t.system + t.idle if sys.platform == "win32" else sum(t[:8])), t.idle
    was, _busy = _busy, now
    if was is None or now[0] <= was[0]:
        return None
    return max(0.0, min(100.0, 100 * (1 - (now[1] - was[1]) / (now[0] - was[0]))))


def _read() -> dict:
    m = psutil.virtual_memory()
    return {**_gpu(), "cpu": _cpu(), "ram": m.total - m.available, "ram_total": m.total,
            "own": psutil.Process().memory_info().rss, "at": round(time.time() * 1000)}


def _loop() -> None:
    global _thread
    fails = 0
    while True:
        t = time.monotonic()
        with _LOCK:
            if t - _asked > IDLE or fails > 5:
                _thread = None
                return
        try:
            _past.append(_read())
            fails = 0
        except Exception as e:  # noqa: BLE001 - numbers for the charts only
            fails += 1
            LOG.info("[H3 depth] couldn't read this computer's numbers: %s", e)
        time.sleep(max(0.1, 1 - (time.monotonic() - t)))


def watch() -> None:
    """keep reading for a while. It happens here, not when a page asks: the charts then go on while another tab or
    another window is open."""
    global _asked, _thread
    with _LOCK:
        _asked = time.monotonic()
        if _thread is None:
            _past.clear()
            _thread = threading.Thread(target=_loop, daemon=True, name="h3depth-stats")
            _thread.start()


def since(at: float) -> dict:
    """the readings after `at` (ms), and when the oldest one was: a page drops what it has from before a break"""
    watch()
    p = list(_past)
    return {"samples": [x for x in p if x["at"] > at], "first": p[0]["at"] if p else None}
