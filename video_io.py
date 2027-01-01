"""Streaming video in / out for the long-video depth nodes (no VHS): ffmpeg reads and writes frames through pipes, so
no video is ever held in memory whole, and the source's audio is copied into every export.

  probe(path)              size (after display rotation), frame rate, duration, audio
  FrameReader              frames as uint8 RGB (or 16-bit grey) numpy arrays, at a chosen size / rate / time range
  VideoWriter              raw frames in -> H.264 / FFV1 16-bit / PNG frames out, plus the source's audio
                           (same start and length as the frames), fed from a thread so the GPU keeps working

ffmpeg is looked for on PATH, in C:/ffmpeg/bin and in imageio-ffmpeg.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

import numpy as np

from .safety import AV_ONLY, FILES_ONLY

NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


NO_FFMPEG = ("ffmpeg is missing. It reads and saves the videos. "
             + ("Open PowerShell, run: winget install Gyan.FFmpeg" if sys.platform == "win32" else
                "In a terminal, run: brew install ffmpeg" if sys.platform == "darwin" else
                "Install it with your package manager, such as: sudo apt install ffmpeg")
             + " - then close ComfyUI completely and start it again.")


def _find(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for d in ("C:/ffmpeg/bin", "C:/Program Files/ffmpeg/bin"):
        q = Path(d) / f"{name}.exe"
        if q.exists():
            return str(q)
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001 - optional
            return None
    return None


def _has_av1(exe: str) -> bool:
    """can this ffmpeg decode AV1 on the CPU? (its own 'av1' decoder only works with some graphics hardware)"""
    try:
        r = subprocess.run([exe, "-hide_banner", "-decoders"], capture_output=True, timeout=20, creationflags=NO_WINDOW)
        return b"libdav1d" in r.stdout or b"libaom-av1" in r.stdout
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def ffmpeg() -> str:
    """the first ffmpeg found, but one that reads AV1 before one that does not"""
    first = _find("ffmpeg")
    if first is None:
        raise RuntimeError(NO_FFMPEG)
    if _has_av1(first):
        return first
    exe = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    for d in os.environ.get("PATH", "").split(os.pathsep) + ["C:/ffmpeg/bin", "C:/Program Files/ffmpeg/bin"]:
        q = os.path.join(d.strip('"'), exe)
        if d and os.path.isfile(q) and os.path.normcase(q) != os.path.normcase(first) and _has_av1(q):
            return q
    return first


def _measure(path: str) -> float:
    """length in seconds of a file that does not say it (a recording that was cut off, a live stream): reads through
    the file without decoding it"""
    r = subprocess.run([ffmpeg(), "-v", "error", "-nostdin", *FILES_ONLY, "-i", path, "-map", "0:v:0", "-c", "copy", "-f", "null",
                        "-progress", "-", "-"], capture_output=True, creationflags=NO_WINDOW)
    t = re.findall(rb"out_time_us=(\d+)", r.stdout)
    return int(t[-1]) / 1e6 if t else 0.0


def _rate(*texts) -> Fraction:
    for t in texts:
        try:
            f = Fraction(t)
            if 0 < f <= 480:                        # 1000/1 and 90000/1 are clocks, not frame rates
                return f
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    return Fraction(24)


def probe(path: str) -> dict:
    """{'width', 'height' (as displayed), 'fps' (Fraction), 'duration' (s), 'frames' (estimate), 'audio' (bool),
    'pix_fmt', 'stream' (index of the picture's stream), 'vcodec', 'acodec'}"""
    st = os.stat(path)
    return dict(_probe(path, st.st_mtime_ns, st.st_size))


@functools.lru_cache(maxsize=512)
def _probe(path: str, _mtime: int, _size: int) -> dict:
    fp = _find("ffprobe")
    if fp is not None:
        # utf-8, not Windows' own code page: titles and comments in the file can hold any character
        out = subprocess.run([fp, "-v", "error", *FILES_ONLY, "-show_streams", "-show_format", "-of", "json", path],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        if out.returncode == 0 and out.stdout:
            meta = json.loads(out.stdout)
            streams = meta.get("streams", [])
            # not the cover picture that downloaders put in the file
            vs = next((s for s in streams if s.get("codec_type") == "video" and s.get("width")
                       and not (s.get("disposition") or {}).get("attached_pic")), None)
            if vs is None:
                raise ValueError(f"{os.path.basename(path)} has no video stream")
            w, h = int(vs["width"]), int(vs["height"])
            rot = 0
            for sd in vs.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
            rot = rot or int(float(vs.get("tags", {}).get("rotate", 0) or 0))
            if abs(rot) % 180 == 90:
                w, h = h, w
            fps = _rate(vs.get("avg_frame_rate"), vs.get("r_frame_rate"))
            dur = float(vs.get("duration") or meta.get("format", {}).get("duration") or 0.0) or _measure(path)
            n = int(vs.get("nb_frames") or 0) or int(round(dur * float(fps)))
            au = next((s for s in streams if s.get("codec_type") == "audio"), None)
            return {"width": w, "height": h, "fps": fps, "duration": dur, "frames": n, "audio": au is not None,
                    "pix_fmt": vs.get("pix_fmt", ""), "stream": int(vs["index"]), "vcodec": vs.get("codec_name", ""),
                    "acodec": au.get("codec_name", "") if au else ""}
    import av  # fallback without ffprobe
    with av.open(path, options=dict(AV_ONLY)) as c:
        vs = next((v for v in c.streams.video if not int(v.disposition) & 0x400), None)
        if vs is None:
            raise ValueError(f"{os.path.basename(path)} has no video stream")
        w, h = vs.codec_context.width, vs.codec_context.height
        try:                                                            # a phone's upright video is stored on its side
            f = next(c.decode(vs), None)
            if f is not None and abs(int(f.rotation)) % 180 == 90:
                w, h = h, w
        except av.FFmpegError:                                          # a damaged start: ffmpeg skips it, as below
            pass
        fps = _rate(vs.average_rate, vs.guessed_rate)
        dur = float(c.duration / 1e6) if c.duration else _measure(path)
        return {"width": w, "height": h, "fps": fps, "duration": dur,
                "frames": vs.frames or int(round(dur * float(fps))), "audio": len(c.streams.audio) > 0,
                "pix_fmt": vs.codec_context.pix_fmt or "", "stream": vs.index, "vcodec": vs.codec_context.codec.canonical_name,
                "acodec": c.streams.audio[0].codec_context.codec.canonical_name if c.streams.audio else ""}


def fps_str(fps: Fraction) -> str:
    return f"{fps.numerator}/{fps.denominator}"


class FrameReader:
    """Frames of `path` from `start` s for `duration` s (None = to the end) at `fps` (None = as stored), scaled to
    (width, height) with `scale_flags` (None = source size). gray16=True reads a 16-bit grey video as uint16 (H, W).
    Iterate for numpy frames; the same arguments always give the same frames."""

    def __init__(self, path: str, width: int, height: int, start: float = 0.0, duration: float | None = None,
                 fps: Fraction | None = None, scale: bool = True, scale_flags: str = "area", gray16: bool = False):
        self.w, self.h, self.gray16 = width, height, gray16
        self.path, self.failed = path, False
        cmd = [ffmpeg(), "-v", "error", "-nostdin"]
        # these have no index: jumping to a time can land after the only picture that starts there, so read up to it
        seek = ["-ss", f"{start:.6f}"] if start > 0 else []
        late = path.lower().endswith((".ts", ".mts", ".m2ts", ".mpg", ".mpeg", ".vob"))
        cmd += ([] if late else seek) + [*FILES_ONLY, "-i", path] + (seek if late else [])
        if duration is not None:
            cmd += ["-t", f"{duration:.6f}"]
        vf = []
        if fps is not None:
            vf.append(f"fps={fps_str(fps)}")
        if scale:
            vf.append(f"scale={width}:{height}:flags={scale_flags}")
        if vf:
            cmd += ["-vf", ",".join(vf)]
        pick = "0:v:0" if gray16 else f"0:{probe(path)['stream']}"
        cmd += ["-an", "-sn", "-map", pick, "-f", "rawvideo", "-pix_fmt", "gray16le" if gray16 else "rgb24", "-"]
        self.frame_bytes = width * height * (2 if gray16 else 3)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW,
                                     bufsize=self.frame_bytes * 2)
        self.count = 0
        self.log: list[str] = []            # ffmpeg's complaints, read as they come so a damaged file can't block it
        self.log_thread = threading.Thread(target=self._drain, daemon=True)
        self.log_thread.start()

    def _drain(self):
        try:
            for line in self.proc.stderr:
                if len(self.log) < 40:
                    self.log.append(line.decode("utf-8", "replace").strip())
        except (OSError, ValueError):
            pass

    def _ended(self):
        """no more frames: the real end, or a file ffmpeg could not read?"""
        if self.failed:
            return
        self.failed = True
        self.log_thread.join(timeout=5)
        code, name = self.proc.wait(), os.path.basename(self.path)
        why = "; ".join(self.log[-3:])
        if self.count == 0:
            raise RuntimeError(f"Can't read {name}: {why or 'no frames in the chosen part of the video'}")
        if code:
            logging.getLogger("h3_depth").warning("[H3 depth] %s: stopped after %d frames: %s", name, self.count, why)

    def read(self) -> np.ndarray | None:
        buf = self.proc.stdout.read(self.frame_bytes)
        if buf is None or len(buf) < self.frame_bytes:
            self._ended()
            return None
        self.count += 1
        if self.gray16:
            return np.frombuffer(buf, "<u2").reshape(self.h, self.w)
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)

    def __iter__(self):
        while True:
            f = self.read()
            if f is None:
                return
            yield f

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for s in (self.proc.stdout, self.proc.stderr):
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


_OPEN: set = set()     # writers not closed yet


def abort_open_writers() -> None:
    """after a cancelled or failed export: stop its encoders, so their unfinished files can be deleted"""
    for w in list(_OPEN):
        w.abort()


class Sound(Mapping):
    """a video's sound for the same time range as its frames, as ComfyUI's AUDIO. Read when a node first asks for it, so it costs
    nothing when it isn't used. More than two channels are mixed down to stereo."""

    def __init__(self, path: str, start: float = 0.0, duration: float | None = None):
        self.path, self.start, self.duration, self._got = path, start, duration, None

    def _read(self) -> dict:
        if self._got is None:
            import av
            import torch
            with av.open(self.path, options=dict(AV_ONLY)) as c:
                a = c.streams.audio[0].codec_context
                rate, ch = a.sample_rate or 48000, min(2, a.channels or 2)
            cmd = [ffmpeg(), "-v", "error", "-nostdin", *(["-ss", f"{self.start:.6f}"] if self.start > 0 else []),
                   *(["-t", f"{self.duration:.6f}"] if self.duration is not None else []), *FILES_ONLY, "-i", self.path, "-map", "0:a:0", "-vn",
                   "-af", "aresample=async=1:first_pts=0",              # sound that starts later than the picture keeps its place
                   "-ar", str(rate), "-ac", str(ch), "-f", "f32le", "-"]
            r = subprocess.run(cmd, capture_output=True, creationflags=NO_WINDOW)
            x = np.frombuffer(r.stdout[:len(r.stdout) // (4 * ch) * 4 * ch], "<f4").reshape(-1, ch)
            if not len(x):
                why = r.stderr.decode("utf-8", "replace").strip()[-300:]
                raise RuntimeError(f"No sound in this part of {os.path.basename(self.path)}" + (f": {why}" if why else "."))
            self._got = {"waveform": torch.from_numpy(np.array(x.T, order="C"))[None], "sample_rate": rate}
        return self._got

    def __getitem__(self, k):
        return self._read()[k]

    def __iter__(self):
        return iter(("waveform", "sample_rate"))

    def __len__(self):
        return 2


class VideoWriter:
    """kind: 'h264' (RGB, 8-bit 4:2:0 BT.709), 'gray8' (H.264 of a grey picture), 'ffv1_gray16' (lossless 16-bit grey
    .mkv), 'png16' (a folder of 16-bit grey PNGs), 'png' (RGB PNGs). put() takes uint8 (H, W, 3) or uint16 (H, W).
    audio_src / audio_start / audio_dur: the source's audio for the same time range (skipped for PNG frames)."""

    def __init__(self, path: str, width: int, height: int, fps: Fraction, kind: str = "h264", crf: int = 16,
                 audio_src: str | None = None, audio_start: float = 0.0, audio_dur: float | None = None,
                 encoder: str = "libx264"):
        self.path, self.kind = path, kind
        gray16 = kind in ("ffv1_gray16", "png16")
        in_fmt = "gray16le" if gray16 else ("gray" if kind == "gray8_raw" else "rgb24")
        cmd = [ffmpeg(), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", in_fmt,
               "-s", f"{width}x{height}", "-r", fps_str(fps), "-i", "-"]
        frames_out = kind in ("png16", "png")
        if audio_src and not frames_out:
            if audio_start > 0:
                cmd += ["-ss", f"{audio_start:.6f}"]
            if audio_dur is not None:
                cmd += ["-t", f"{audio_dur:.6f}"]
            cmd += [*FILES_ONLY, "-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k"]
        if kind in ("png16", "png"):
            os.makedirs(path, exist_ok=True)
            cmd += ["-c:v", "png", "-pix_fmt", "gray16be" if kind == "png16" else "rgb24", "-start_number", "0",
                    os.path.join(path, "%06d.png")]
        elif kind == "ffv1_gray16":
            cmd += ["-c:v", "ffv1", "-level", "3", "-slices", "4", "-slicecrc", "1", "-g", "1", "-pix_fmt", "gray16le",
                    path]
        else:
            # even size for 4:2:0; RGB -> YUV with the BT.709 matrix, tagged (players assume 709 for HD)
            vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
            if kind != "gray8":
                vf += ",scale=out_color_matrix=bt709:out_range=tv"
            cmd += ["-vf", vf]
            if encoder == "libx264":
                cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]
            else:  # h264_nvenc / hevc_nvenc
                cmd += ["-c:v", encoder, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
                        "-pix_fmt", "yuv420p"]
            cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
            if path.lower().endswith((".mp4", ".mov", ".m4v")):
                cmd += ["-movflags", "+faststart"]
                if encoder == "hevc_nvenc":
                    cmd += ["-tag:v", "hvc1"]
            cmd.append(path)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.err: list[BaseException] = []
        self.count = 0
        _OPEN.add(self)
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        try:
            while True:
                b = self.q.get()
                if b is None:
                    return
                self.proc.stdin.write(b)
        except BaseException as e:  # noqa: BLE001 - raised on the caller's thread
            self.err.append(e)

    def put(self, frame: np.ndarray):
        if self.err:
            raise RuntimeError(f"video encoder failed: {self._stderr()}") from self.err[0]
        if frame.dtype == np.uint16:
            frame = frame.astype("<u2", copy=False)
        self.q.put(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def _stderr(self) -> str:
        try:
            return self.proc.stderr.read().decode(errors="replace").strip()[-800:]
        except Exception:  # noqa: BLE001
            return ""

    def close(self):
        _OPEN.discard(self)
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        err = self._stderr()
        if self.proc.wait() != 0 or self.err:
            raise RuntimeError(f"ffmpeg failed writing {os.path.basename(self.path)}: {err}")

    def abort(self):
        _OPEN.discard(self)
        try:
            self.proc.kill()
            self.proc.wait()
        except Exception:  # noqa: BLE001
            pass
        try:                                                            # let the thread end, and its frames with it
            while True:
                self.q.get_nowait()
        except queue.Empty:
            self.q.put(None)
