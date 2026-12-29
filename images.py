"""Still pictures: read almost any format, and save results as pictures.

The depth model works on video, so a picture is worked on as a very short clip that doesn't move (run_depth pads one frame to
the shortest clip the model takes) and the depth of one frame is kept. All later steps already work with one frame.

  load(path)        the picture upright, as 8-bit sRGB (H, W, 3): Pillow first, then ffmpeg (EXR, HDR, JPEG XL, 16-bit TIFF)
  as_frame(path)    the same as a PNG in the temp folder, which the video readers can open
  save16 / save8    16-bit grey / 8-bit PNG
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import threading
import warnings
from fractions import Fraction

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

import folder_paths

from . import video_io
from .safety import FILES_ONLY

LOG = logging.getLogger("h3_depth")
HEIF = (".heic", ".heif", ".hif")
FLOAT = (".exr", ".hdr", ".pfm", ".rgbe")                      # brightness as light, not as screen values
IMAGE_EXT = (".png", ".apng", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".avif", ".bmp", ".dib", ".tif", ".tiff", ".gif", ".tga", ".jp2",
             ".j2k", ".jpx", ".jxl", ".psd", ".dds", ".qoi", ".pcx", ".ppm", ".pgm", ".pbm", ".pnm", ".sgi", ".dpx") + HEIF + FLOAT
# only these of Pillow's readers: some of the others start other programs (EPS) or fetch data
PILLOW = ("PNG", "JPEG", "MPO", "WEBP", "AVIF", "BMP", "DIB", "TIFF", "GIF", "TGA", "JPEG2000", "PSD", "DDS", "QOI", "PCX", "PPM",
          "SGI", "HEIF")
MOST = 300_000_000                                                     # pixels: a small file can claim to be endless
_LOCK = threading.Lock()


def is_image(path: str) -> bool:
    return path.lower().endswith(IMAGE_EXT)


def _known() -> list[str]:
    Image.init()
    return [f for f in PILLOW if f in Image.OPEN]


def is_still(path: str) -> bool:
    """a picture that doesn't move; an animated GIF is a video"""
    if not is_image(path):
        return False
    if path.lower().endswith(".gif"):
        try:
            with Image.open(path, formats=["GIF"]) as im:
                return not getattr(im, "is_animated", False)
        except Exception:  # noqa: BLE001 - load() says what is wrong with it
            return True
    return True


def _heif() -> bool:
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        return True
    except Exception:  # noqa: BLE001 - optional
        return False


def _srgb(im: Image.Image) -> Image.Image:
    """the colours as a normal screen shows them, for photos with their own colour profile (phones: Display P3, print: CMYK)"""
    icc = im.info.get("icc_profile")
    if icc and im.mode in ("RGB", "CMYK"):
        try:
            return ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):             # a broken profile: the plain colours
            pass
    return im.convert("RGB")


def _pillow(path: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with Image.open(path, formats=_known()) as im:
            if im.width * im.height > MOST:
                raise ValueError(f"{os.path.basename(path)} is too big ({im.width} x {im.height})")
            im.seek(0)
            im.load()
            icc, im = im.info.get("icc_profile"), ImageOps.exif_transpose(im)
            if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):        # more than 8 bits, or no fixed range
                a = np.asarray(im).astype(np.float32)
                top = max(65535.0, float(a.max())) if im.mode != "F" else 255.0 if a.max() > 1 else 1.0
                g = (np.clip(a / top, 0, 1) * 255 + 0.5).astype(np.uint8)
                return np.repeat(g[..., None], 3, -1)
            if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in im.info:
                im = im.convert("RGBA")                                # see-through parts: on grey, not on what is hidden there
                back = Image.new("RGBA", im.size, (128, 128, 128, 255))
                im = Image.alpha_composite(back, im).convert("RGB")
            if icc:
                im.info["icc_profile"] = icc
            return np.asarray(_srgb(im)).copy()


def _ffmpeg(path: str) -> np.ndarray:
    light = path.lower().endswith(FLOAT)
    r = subprocess.run([video_io.ffmpeg(), "-v", "error", "-nostdin", *FILES_ONLY, "-i", path, "-frames:v", "1", "-an", "-sn", "-pix_fmt",
                        *(("gbrpf32le", "-c:v", "pfm") if light else ("rgb24", "-c:v", "ppm")), "-f", "image2pipe", "-"],
                       capture_output=True, timeout=120, creationflags=video_io.NO_WINDOW)
    if r.returncode or not r.stdout:
        raise ValueError(r.stderr.decode("utf-8", "replace").strip()[-200:] or "there is no picture in it")
    if not light:
        with Image.open(io.BytesIO(r.stdout), formats=["PPM"]) as im:
            if im.width * im.height > MOST:
                raise ValueError("it is too big")
            return np.asarray(im.convert("RGB")).copy()
    _, dims, scale, raw = r.stdout.split(b"\n", 3)                      # PFM: the rows go from the bottom up
    w, h = map(int, dims.split())
    a = np.frombuffer(raw, "<f4" if float(scale) < 0 else ">f4").reshape(h, w, -1)[::-1].astype(np.float32)
    a = np.repeat(a, 3, -1) if a.shape[2] == 1 else a[..., :3]
    a = np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=0.0).clip(0)
    a = a / max(1.0, float(np.percentile(a.max(-1), 99)))              # brighter than white: brought down into range
    a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.maximum(a, 1e-8) ** (1 / 2.4) - 0.055)
    return (a.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def load(path: str) -> np.ndarray:
    name, heif = os.path.basename(path), path.lower().endswith(HEIF)
    if heif and not _heif():
        LOG.warning('[H3 depth] %s: for HEIC photos, run this in a terminal and restart ComfyUI: "%s" -m pip install pillow-heif', name, sys.executable)
        raise ValueError(f"Can't read {name}: HEIC needs the pillow-heif package (see the console), or save it as JPG")
    first = _ffmpeg if path.lower().endswith(FLOAT) else _pillow
    why = None
    for read in (first, _pillow if first is _ffmpeg else _ffmpeg):
        try:
            a = read(path)
            if min(a.shape[:2]) < 8:
                raise ValueError(f"it is only {a.shape[1]} x {a.shape[0]}")
            return a
        except Exception as e:  # noqa: BLE001 - the other reader may do it
            why = why or ("the file is damaged or isn't a picture" if isinstance(e, UnidentifiedImageError) else e)
    raise ValueError(f"Can't read {name}: {why}")


def size(path: str) -> tuple[int, int]:
    """(width, height) as displayed, from the file's header where that is possible"""
    if not path.lower().endswith(FLOAT) and (not path.lower().endswith(HEIF) or _heif()):
        try:
            with Image.open(path, formats=_known()) as im:
                turned = im.getexif().get(0x0112, 1) in (5, 6, 7, 8)
                return (im.height, im.width) if turned else (im.width, im.height)
        except Exception:  # noqa: BLE001 - not Pillow's
            pass
    h, w = load(path).shape[:2]
    return w, h


def source(path: str) -> dict:
    """a picture as the depth nodes' video: one frame"""
    f = as_frame(path)
    return {**f, "fps": "24", "source_fps": "24", "resample": False, "start": 0.0, "duration": None, "frames_est": 1, "audio": False,
            "still": True, "original": path}


def small(path: str, width: int, eye: bool = False) -> bytes:
    """a JPEG thumbnail; eye: the left half of a 3D picture"""
    im = Image.fromarray(load(path))
    if eye:
        im = im.crop((0, 0, im.width // 2, im.height))
    im.thumbnail((width, width * 2))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=85)
    return out.getvalue()


def as_video(path: str) -> str:
    """one second of video that shows the picture: the page's player and the 3D monitor then work as they do for videos"""
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.normcase(os.path.abspath(path))}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]
    d = os.path.join(folder_paths.get_temp_directory(), "h3_depth", "stills")
    out = os.path.join(d, key + ".mp4")
    with _LOCK:
        if not os.path.isfile(out):
            os.makedirs(d, exist_ok=True)
            im = Image.fromarray(load(path))
            s = min(1.0, 3840 / im.width, 2160 / im.height)            # what every browser can play
            im = im.resize((max(2, round(im.width * s / 2) * 2), max(2, round(im.height * s / 2) * 2)), Image.LANCZOS)
            part = out[:-4] + ".part.mp4"
            wr = video_io.VideoWriter(part, im.width, im.height, Fraction(1), kind="h264", crf=10)
            wr.put(np.asarray(im))
            wr.close()
            os.replace(part, out)
    return out


class StillWriter:
    """in place of video_io.VideoWriter: the one frame as a PNG"""

    def __init__(self, path: str):
        self.path, self.count, self.frame = path, 0, None

    def put(self, a: np.ndarray):
        if self.frame is None:
            self.frame, self.count = np.array(a), 1

    def close(self):
        if self.frame is None:
            raise RuntimeError(f"nothing to save in {os.path.basename(self.path)}")
        (save16 if self.frame.dtype == np.uint16 else save8)(self.path, self.frame)


def swap_halves(path: str, out: str) -> str:
    with Image.open(path, formats=["PNG"]) as im:
        a = np.asarray(im.convert("RGB"))
    w = a.shape[1] // 2
    return save8(out, np.concatenate([a[:, w:], a[:, :w]], 1))


def as_frame(path: str) -> dict:
    """{'path': a PNG in the temp folder, 'width', 'height'}: made once per file"""
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.normcase(os.path.abspath(path))}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:16]
    d = os.path.join(folder_paths.get_temp_directory(), "h3_depth", "stills")
    png, note = os.path.join(d, key + ".png"), os.path.join(d, key + ".json")
    with _LOCK:
        if not (os.path.isfile(png) and os.path.isfile(note)):
            os.makedirs(d, exist_ok=True)
            a = load(path)
            save8(png, a, 1)
            with open(note, "w", encoding="utf-8") as f:
                json.dump({"width": a.shape[1], "height": a.shape[0]}, f)
        with open(note, encoding="utf-8") as f:
            return {"path": png, **json.load(f)}


def _write(path: str, im: Image.Image, level: int) -> str:
    part = path + ".part"
    try:
        im.save(part, "PNG", compress_level=level)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return path


def save8(path: str, a: np.ndarray, level: int = 4) -> str:
    """uint8 (H, W) or (H, W, 3)"""
    return _write(path, Image.fromarray(np.ascontiguousarray(a)), level)


def save16(path: str, a: np.ndarray, level: int = 4) -> str:
    """uint16 (H, W), every value as it is"""
    return _write(path, Image.fromarray(np.ascontiguousarray(a.astype(np.uint16))), level)
