"""Live numbers about the computer for the app's Progress panel: graphics card (NVIDIA's own library, comes with the
driver), video memory, memory and processor. Everything here works without admin rights; what a computer can't tell is None."""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time

import psutil
import torch

import comfy.model_management as mm

LOG = logging.getLogger("h3_depth")
_LOCK = threading.Lock()
_last: tuple = (0.0, None)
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


def sample() -> dict:
    global _last
    with _LOCK:
        now = time.monotonic()
        if _last[1] is None or now - _last[0] > 0.7:                    # several pages open: one reading for all
            m = psutil.virtual_memory()
            _last = (now, {**_gpu(), "cpu": _cpu(), "ram": m.total - m.available, "ram_total": m.total,
                           "own": psutil.Process().memory_info().rss})
        return _last[1]
