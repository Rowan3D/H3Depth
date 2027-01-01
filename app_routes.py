"""Web routes for the H3Depth panel (web/h3depth.js). They only answer a browser running on the same computer, and only
ComfyUI's own page there (safety.own_browser). Every path is checked first (folders.check): only ComfyUI's input, output
and temp folders and the folders the user has allowed are listed, read or saved in.

  POST /h3depth/resolve   {paths}                 videos of the given files / folders, with size and length
  GET  /h3depth/browse    ?path=                  sub-folders and videos of one folder, for the file browser
  POST /h3depth/allow     {start}                 opens the system's folder window: what is picked there is allowed
  GET  /h3depth/allowed?path=                     is this folder allowed
  POST /h3depth/forget    {path}                  take a folder off that list again
  POST /h3depth/locate    {items, recent}         where dropped files / folders are on disk (a browser only tells names)
  PUT  /h3depth/upload    ?name=                  copy a dropped file that could not be found into ComfyUI's input folder
  GET  /h3depth/thumb     ?path=&t=&eye=1         a small still, at t seconds; eye: one eye of a side by side 3D video
  POST /h3depth/saved     {folder, save_to, ...}  the 3D videos in a folder (else where results are saved), newest first
  GET  /h3depth/video     ?path=                  the video itself, for the player
  POST /h3depth/proxy     {path}                  a small H.264 copy (temp folder) of one the browser can't play
  GET  /h3depth/info                              which optional model files are installed
  GET  /h3depth/models                            the missing model files and running downloads
  POST /h3depth/download  {key, stop}             fetch one of them (downloads.py's list only), or stop
  GET  /h3depth/stats     ?since=                 load, temperature and memory of the computer, one reading a second
  GET  /h3depth/runs                              how far each video is or how it ended, for a page opened again
  POST /h3depth/swap      {path, crf}             save one of our 3D videos with the eyes the other way round
  POST /h3depth/open      {path}                  show a results folder in the file manager
  GET  /h3depth/monitor                           is an Owl3D Shift 3D monitor there, and is it showing our video
  POST /h3depth/monitor   {on}                    switch that on or off (shift3d.py)
  GET, POST /h3depth/monitor/show                 the video selected in the app; .../monitor/page draws it on the Shift
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import subprocess
import sys
import time
from collections import OrderedDict

from aiohttp import web

import folder_paths
from server import PromptServer

from . import folders, images, safety, video_io
from .app_node import OWN_OUTPUT, _view_item, folder_videos, is_media, is_video, natural, out_dir

LOG = logging.getLogger("h3_depth")
routes = PromptServer.instance.routes
_THUMBS: OrderedDict = OrderedDict()
_INFO: OrderedDict = OrderedDict()
_SEM = asyncio.Semaphore(3)


def _local(fn):
    async def wrap(request):
        if not safety.own_browser(request):
            return web.json_response({"error": "Browsing files only works on the computer ComfyUI runs on."}, status=403)
        try:
            return await fn(request)
        except (OSError, ValueError, KeyError, TypeError) as e:
            return web.json_response({"error": str(getattr(e, "strerror", None) or e)}, status=400)
    return wrap


def _cached(cache, key, make, size):
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    v = cache[key] = make()
    while len(cache) > size:
        cache.popitem(last=False)
    return v


def _key(p):
    st = os.stat(p)
    return os.path.normcase(p), st.st_mtime_ns, st.st_size


def _describe(p):
    def make():
        try:
            if images.is_still(p):
                w, h = images.size(p)
                return {"width": w, "height": h, "fps": 0, "duration": 0, "audio": False, "sound": "", "still": True}
            i = video_io.probe(p)
            return {"width": i["width"], "height": i["height"], "fps": round(float(i["fps"]), 3),
                    "duration": round(i["duration"], 2), "audio": i["audio"],
                    "sound": i["acodec"]}
        except Exception as e:  # noqa: BLE001 - shown on the video's row
            LOG.warning("[H3 depth] %s: %s", p, e)
            why = str(e).split(": ", 1)[-1][:120]
            return {"error": why[:1].upper() + why[1:] if images.is_image(p) else "Can't read this video"}
    return {"path": p, "name": os.path.basename(p), "folder": os.path.dirname(p), **_cached(_INFO, _key(p), make, 4000)}


@routes.post("/h3depth/resolve")
@_local
async def resolve(request):
    paths = (await request.json())["paths"]
    files, errors, seen, blocked = [], [], set(), []
    for p in paths:
        p = str(p).strip().strip('"')
        if not p:
            continue
        try:
            p = folders.any_path(p)
            if os.path.isdir(p):
                got = await asyncio.to_thread(folder_videos, p)
                if not got:
                    errors.append(f"No videos or pictures in {p}")
            elif os.path.isfile(p):
                got = [p] if p.lower().endswith(folder_ext()) or images.is_image(p) else []
                if not got:
                    errors.append(f"Not a video or picture: {os.path.basename(p)}")
            else:
                got = []
                errors.append(f"Not found: {p}")
        except folders.NotAllowed:                                      # stays in the list, to be allowed there
            got = []
            if os.path.normcase(p) not in seen:
                seen.add(os.path.normcase(p))
                blocked.append({"path": p, "name": os.path.basename(p) or p, "folder": os.path.dirname(p), "blocked": True,
                                "error": "Folder not allowed yet"})
        except OSError as e:
            got = []
            errors.append(f"{p}: {e.strerror}")
        except ValueError as e:
            got = []
            errors.append(str(e))
        for f in got:
            k = os.path.normcase(f)
            if k not in seen:
                seen.add(k)
                files.append(f)

    async def one(f):
        async with _SEM:
            return await asyncio.to_thread(_describe, f)
    return web.json_response({"videos": [*await asyncio.gather(*(one(f) for f in files)), *blocked], "errors": errors})


def folder_ext():
    from .nodes_video import VIDEO_EXT
    return VIDEO_EXT


def _browse(path):
    places = [{"name": os.path.basename(p) or p, "path": p, "mine": True} for p in folders.allowed()]
    places += [{"name": f"ComfyUI {n}", "path": p} for n, p in zip(("input", "output"), folders.own())]
    path = folders.check(path) if path.strip() else next((x["path"] for x in places if os.path.isdir(x["path"])), places[-1]["path"])
    if os.path.isfile(path):
        path = os.path.dirname(path)
    subs, videos = [], []
    with os.scandir(path) as it:
        for e in it:
            try:
                if e.name.startswith((".", "$")) or e.name == "System Volume Information":
                    continue
                if e.is_dir():
                    if not (sys.platform == "win32" and e.stat(follow_symlinks=False).st_file_attributes & 0x2):  # hidden
                        subs.append({"name": e.name, "path": os.path.join(path, e.name)})
                elif is_media(e.name) and folders.stays(e):
                    videos.append({"name": e.name, "still": not is_video(e.name), "path": os.path.join(path, e.name), "size": e.stat().st_size})
            except OSError:
                continue
    parent = os.path.dirname(path)
    return {"path": path, "parent": parent if parent != path and folders.ok(parent) else None, "places": places,
            "folders": sorted(subs, key=lambda x: natural(x["name"])),
            "videos": sorted(videos, key=lambda x: natural(x["name"]))}


@routes.get("/h3depth/browse")
@_local
async def browse(request):
    return web.json_response(await asyncio.to_thread(_browse, request.query.get("path", "")))


@routes.post("/h3depth/allow")
@_local
async def allow(request):
    b = await request.json()
    start = str(b.get("start") or "")
    if not start and b.get("dropped"):                                  # most likely the folder the file was dropped from
        start = next(iter(await asyncio.to_thread(_explorer_folders)), "")
    try:
        start = safety.local_path(start) if start else ""
        start = start if os.path.isdir(start) else os.path.dirname(start)
    except ValueError:
        start = ""
    return web.json_response({"folder": await asyncio.to_thread(folders.allow, start)})


@routes.get("/h3depth/allowed")
@_local
async def is_allowed(request):
    return web.json_response({"ok": folders.ok(safety.local_path(request.query["path"]))})


@routes.post("/h3depth/forget")
@_local
async def forget(request):
    folders.forget((await request.json())["path"])
    return web.json_response({})


def _explorer_folders():
    """folders open in Windows Explorer right now: a dropped file nearly always comes from one of them"""
    if sys.platform != "win32":
        return []
    ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
          "(New-Object -ComObject Shell.Application).Windows()|%{try{$_.Document.Folder.Self.Path}catch{}}")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, timeout=6,
                           creationflags=video_io.NO_WINDOW)
        return [p for p in (x.strip() for x in r.stdout.decode("utf-8", "replace").splitlines()) if p and not p.startswith("\\\\") and os.path.isdir(p)]
    except Exception:  # noqa: BLE001 - the other places are still searched
        return []


def _parts(name):
    parts = str(name).split("/")
    if any(x in ("", ".", "..") or any(c in x for c in "\\:") for x in parts):
        raise TypeError(name)
    return parts


def _same(path, item):
    """is this file / folder the dropped one: the name plus size and date, or the folder's own files"""
    try:
        if item.get("kind") == "folder":
            kids = item.get("children") or []
            return os.path.isdir(path) and bool(kids) and all(
                os.path.isfile(q) and os.path.getsize(q) == k["size"] for k in kids[:8]
                for q in [os.path.join(path, *_parts(k["name"]))])
        st = os.stat(path)
        return os.path.isfile(path) and st.st_size == item["size"] and abs(st.st_mtime * 1000 - item["mtime"]) < 2500
    except (OSError, KeyError, TypeError):
        return False


def _locate(items, recent, explorer=None, budget=4.0):
    """looks in allowed folders only"""
    found = {}

    def may(p):
        try:
            return os.path.isdir(folders.check(p))
        except ValueError:
            return False
    near = [p for p in [*(explorer if explorer is not None else _explorer_folders()), *recent] if may(p)]
    known = [p for p in [*folders.allowed(), folders.own()[0]] if os.path.isdir(p)]

    def check(d, last=False):
        for i, it in enumerate(items):
            name = str(it.get("name", ""))
            if i in found or not name or name in (".", "..") or any(c in name for c in "/\\:"):
                continue
            if folders.ok(os.path.join(d, name)) and _same(os.path.join(d, name), it):
                found[i] = os.path.normpath(os.path.join(d, name))
        return len(found) == len(items)

    for d in near + known:
        if check(d) or (d in near and may(os.path.dirname(d)) and check(os.path.dirname(d))):
            return found
    end = time.monotonic() + budget                                     # then a short look below the usual folders
    level = [(d, 0) for d in dict.fromkeys(near + known)]
    while level and time.monotonic() < end:
        d, depth = level.pop(0)
        try:
            with os.scandir(d) as it:
                subs = [e.path for e in it if not e.name.startswith((".", "$", "node_modules")) and e.is_dir(follow_symlinks=False)]
        except OSError:
            continue
        for s in subs:
            if check(s):
                return found
            if depth < 3:
                level.append((s, depth + 1))
            if time.monotonic() > end:
                break
    return found


@routes.post("/h3depth/locate")
@_local
async def locate(request):
    b = await request.json()
    items = b["items"][:200]
    f = await asyncio.to_thread(_locate, items, b.get("recent", [])[:12])
    return web.json_response({"paths": [f.get(i) for i in range(len(items))]})


@routes.put("/h3depth/upload")
@_local
async def upload(request):
    name = os.path.basename(request.query["name"].replace("\\", "/"))
    if not is_media(name) or re.search(r'[<>:"|?*\x00-\x1f]', name):
        raise ValueError(f"not a video or picture: {name}")
    d = os.path.join(folder_paths.get_input_directory(), "h3_depth")
    os.makedirs(d, exist_ok=True)
    stem, ext = os.path.splitext(name)
    out, n = os.path.join(d, name), 1
    while os.path.exists(out):
        out, n = os.path.join(d, f"{stem} ({n}){ext}"), n + 1
    part = out + ".part"
    try:
        with open(part, "wb") as f:
            async for chunk in request.content.iter_chunked(1 << 20):
                await asyncio.to_thread(f.write, chunk)
        want = request.content_length
        if want is not None and os.path.getsize(part) != want:
            raise ValueError("the copy stopped early")
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return web.json_response({"path": os.path.abspath(out)})


# RLF: right eye on the left (cross-eyed), LRF: left eye on the left (parallel); both eyes at full width
EYES = re.compile(r"(?:^|[^a-z0-9])(?:RLF|LRF)(?=[^a-z0-9]|$)", re.I)


def _saved(where, budget=4.0, most=2000):
    """3D videos and pictures, told by their names, in these folders and the ones below: (items, was anything left out)"""
    items, seen, end = [], set(), time.monotonic() + budget
    level = [(os.path.abspath(d), 0) for d in where]
    while level:
        d, depth = level.pop(0)
        if os.path.normcase(d) in seen or not folders.ok(d):
            continue
        seen.add(os.path.normcase(d))
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.name.startswith((".", "$")):
                            continue
                        if e.is_dir(follow_symlinks=False):
                            if depth < 3:
                                level.append((e.path, depth + 1))
                        elif EYES.search(os.path.splitext(e.name)[0]) and (e.name.lower().endswith(folder_ext()) or images.is_image(e.name)) and folders.stays(e):
                            items.append({"path": e.path, "name": e.name, "mtime": e.stat().st_mtime})
                    except OSError:
                        continue
        except OSError:
            continue
        if time.monotonic() > end:
            break
    items.sort(key=lambda x: -x["mtime"])
    return items[:most], bool(level) or len(items) > most


_LISTED: set = set()                                                    # folders the Saved tab has shown


@routes.post("/h3depth/saved")
@_local
async def saved(request):
    b = await request.json()
    if b.get("folder"):
        where = [folders.check(b["folder"])]
        if not os.path.isdir(where[0]):
            raise ValueError(f"Folder not found: {where[0]}")
    elif b["save_to"] == "next to the video":
        where = [p for p in map(safety.local_path, b.get("videos", [])[:50]) if folders.ok(p)]
    else:
        where = [out_dir("", b["save_to"], b["output_folder"], b["custom_folder"])]
    _LISTED.update(os.path.normcase(d) for d in where)
    items, more = await asyncio.to_thread(_saved, where)
    return web.json_response({"folders": where, "items": items, "more": more})


def _thumb(p, t=None, eye=False):
    def make():
        if images.is_image(p):
            try:
                return images.small(p, 320 if eye else 192, eye)
            except ValueError as e:
                LOG.warning("[H3 depth] %s", e)
                return b""
        for at in (["1"] if t is None else [f"{t:.2f}"]) + ["0"]:
            r = subprocess.run([video_io.ffmpeg(), "-v", "error", "-nostdin", "-ss", at, *safety.FILES_ONLY, "-i", p, "-frames:v", "1", "-vf",
                                "crop=iw/2:ih:0:0,scale=320:-2" if eye else "scale=192:-2", "-q:v", "5", "-f", "mjpeg", "-"], capture_output=True, timeout=20,
                               creationflags=video_io.NO_WINDOW)
            if r.stdout:
                return r.stdout
        return b""
    return _cached(_THUMBS, (_key(p), t, eye), make, 900)


@routes.get("/h3depth/thumb")
@_local
async def thumb(request):
    p = folders.check(request.query["path"])
    if not (p.lower().endswith(folder_ext()) or images.is_image(p)) or not os.path.isfile(p):
        return web.Response(status=404)
    t = max(0.0, float(request.query["t"])) if "t" in request.query else None
    async with _SEM:
        data = await asyncio.to_thread(_thumb, p, t, "eye" in request.query)
    return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "max-age=3600"}) if data \
        else web.Response(status=404)


def _video(path):
    p = folders.check(path)
    if not (p.lower().endswith(folder_ext()) or images.is_image(p)) or not os.path.isfile(p):
        raise ValueError(f"Not found: {p}")
    return p


@routes.get("/h3depth/video")
@_local
async def video(request):
    p = _video(request.query["path"])
    if await asyncio.to_thread(images.is_still, p):                     # a picture: as a video that doesn't move
        async with _SEM:
            p = await asyncio.to_thread(images.as_video, p)
    kind = {".mov": "video/mp4", ".m4v": "video/mp4", ".mp4": "video/mp4", ".webm": "video/webm",
            ".mkv": "video/webm"}.get(os.path.splitext(p)[1].lower(), "application/octet-stream")
    return web.FileResponse(p, headers={"Content-Type": kind, "Cache-Control": "no-cache",
                                        "X-Content-Type-Options": "nosniff"})      # answers range requests


_PROXY: dict = {}


def _proxy(p):
    d = os.path.join(folder_paths.get_temp_directory(), "h3_depth", "proxy")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, hashlib.sha1(repr(_key(p)).encode()).hexdigest()[:16] + ".mp4")
    if not os.path.isfile(out):                                         # on the CPU, and not on all of its cores
        part = out + ".part"
        i = video_io.probe(p)
        picture = ["-c:v", "copy"] if i["vcodec"] == "h264" and i["pix_fmt"] in ("yuv420p", "yuvj420p") else [
            "-vf", "scale=-2:min(540\\,trunc(ih/2)*2),format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf",
            "25", "-g", "12", "-threads", "4"]                          # H.264 only needs another container: seconds
        r = subprocess.run([video_io.ffmpeg(), "-y", "-v", "error", "-nostdin", "-threads", "4", *safety.FILES_ONLY, "-i", p, "-map",
                            f"0:{i['stream']}", "-map", "0:a:0?", *picture, "-c:a", "aac", "-ac", "2", "-movflags",
                            "+faststart", "-f", "mp4", part], capture_output=True, creationflags=video_io.NO_WINDOW)
        if r.returncode:
            LOG.warning("[H3 depth] preview of %s: %s", p, r.stderr.decode(errors="replace")[-400:])
            raise ValueError("Can't show this video, but it may still process.")
        os.replace(part, out)
    return out


@routes.post("/h3depth/proxy")
@_local
async def proxy(request):
    p = _video((await request.json())["path"])
    k = _key(p)
    if k not in _PROXY:                                                 # one job per video, however often it is asked for
        _PROXY[k] = asyncio.ensure_future(asyncio.to_thread(_proxy, p))
    try:
        return web.json_response({"path": await asyncio.shield(_PROXY[k])})
    except ValueError:
        _PROXY.pop(k, None)
        raise


@routes.get("/h3depth/info")
@_local
async def info(request):
    from .nodes_video import _head_kind, _inpaint_choices, _list, _RESEARCH_INPAINT
    inp = _inpaint_choices()
    return web.json_response({
        "x2": any(_head_kind(n) == "head_2x" for n in _list("depth_heads")),
        "inpaint": bool(folder_paths.get_filename_list("rowan_inpaint")) or inp[0] == _RESEARCH_INPAINT})


@routes.get("/h3depth/models")
@_local
async def models(request):
    from . import downloads
    return web.json_response({"files": await asyncio.to_thread(downloads.state)})


@routes.post("/h3depth/download")
@_local
async def download(request):
    from . import downloads
    r = await request.json()
    if r["key"] not in downloads.FILES:
        raise ValueError("Unknown file")
    (downloads.cancel if r.get("stop") else downloads.start)(r["key"])
    return web.json_response({})


@routes.get("/h3depth/stats")
async def stats(request):                                               # numbers only, so also for a phone on the network
    from . import stats as s
    try:
        at = float(request.query.get("since", 0))
    except ValueError:
        at = 0.0
    return web.json_response(s.since(at))


@routes.get("/h3depth/runs")
@_local
async def last_runs(request):
    from .app_node import runs
    return web.json_response({"runs": runs()})


_SWAPS: dict = {}


@routes.post("/h3depth/swap")
@_local
async def swap(request):
    from . import export3d
    b = await request.json()
    p = folders.check(b["path"])
    export3d.swapped_name(p)                                            # only our own 3D videos
    if not os.path.isfile(p):
        raise ValueError(f"Not found: {p}")
    if p not in _SWAPS:
        last = [0.0]

        def tell(x):
            if time.monotonic() - last[0] > 0.3:
                last[0] = time.monotonic()
                PromptServer.instance.send_sync("h3depth.swap", {"path": p, "done": x})
        _SWAPS[p] = asyncio.ensure_future(asyncio.to_thread(export3d.swap_eyes, p, int(b.get("crf", 16)), tell))
    try:
        out = await asyncio.shield(_SWAPS[p])
    except RuntimeError as e:
        raise ValueError(str(e)) from e
    finally:
        if p in _SWAPS and _SWAPS[p].done():
            _SWAPS.pop(p)
    return web.json_response({"path": out, "view": await asyncio.to_thread(_view_item, out)})


@routes.post("/h3depth/open")
@_local
async def open_folder(request):
    p = folders.check((await request.json())["path"])
    if not os.path.isdir(p):
        raise ValueError(f"Folder not found: {p}")
    if not (safety.inside(p, folder_paths.get_output_directory()) or os.path.normcase(p) in _LISTED
            or await asyncio.to_thread(lambda: any(OWN_OUTPUT.search(n) for n in os.listdir(p)))):
        raise ValueError("Only folders with results of this app can be opened")
    safety.show_folder(p)
    return web.json_response({})


@routes.get("/h3depth/monitor")
@_local
async def monitor(request):
    from . import shift3d
    return web.json_response(await asyncio.to_thread(shift3d.state))


@routes.post("/h3depth/monitor")
@_local
async def monitor_switch(request):
    from . import shift3d
    on = bool((await request.json())["on"])
    try:
        if on:
            await asyncio.to_thread(shift3d.turn_on, f"{request.scheme}://{request.host}/h3depth/monitor/page")    # loopback: _local
        else:
            await asyncio.to_thread(shift3d.turn_off)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        raise ValueError("Owl3D didn't answer." if isinstance(e, subprocess.TimeoutExpired) else str(e)) from e
    return web.json_response(await asyncio.to_thread(shift3d.state))


@routes.get("/h3depth/monitor/show")
@_local
async def monitor_shown(request):
    from . import shift3d
    return web.json_response(shift3d.show())


@routes.post("/h3depth/monitor/show")
@_local
async def monitor_show(request):
    from . import shift3d
    PromptServer.instance.send_sync("h3depth.show", shift3d.show(await request.json()))
    return web.json_response({})


@routes.get("/h3depth/monitor/page")
@_local
async def monitor_page(request):
    return web.FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "shift.html"),
                            headers={"Cache-Control": "no-cache"})
