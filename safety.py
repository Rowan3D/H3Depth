"""What the app may read, open and talk to.

Files are only read and saved in ComfyUI's own folders and in folders the user has allowed (folders.py). The web routes only
answer a browser on the same computer (own_browser), names from a workflow stay inside ComfyUI's own folders (comfy_file),
network addresses are refused (local_path), folders are opened in the file manager only, and downloads stay on the sites they
are meant for."""
from __future__ import annotations

import ipaddress
import os
import subprocess
import sys
import urllib.parse
import urllib.request

import folder_paths

# ffmpeg input options: a video file can name addresses to load, so only files are read. And a playlist (HLS, DASH, concat) can
# name other files, whatever its own name ends in, so only formats that hold their own picture and sound are read.
FORMATS = ("mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,asf,flv,live_flv,gif,apng,jpegxl_anim,image2,"
           + ",".join(f"{x}_pipe" for x in ("bmp", "dds", "dpx", "exr", "gif", "hdr", "j2k", "jpeg", "jpegxl", "pam", "pbm", "pcx", "pfm", "pgm",
                                            "png", "ppm", "psd", "qoi", "sgi", "tiff", "webp")))
FILES_ONLY = ["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS]
AV_ONLY = {"protocol_whitelist": "file", "format_whitelist": FORMATS}   # the same for PyAV
# a proxy or tunnel on this computer makes everyone look local, but says so with one of these
FORWARDED = ("Forwarded", "Via", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "CF-Connecting-IP", "True-Client-IP",
             "Tailscale-User-Login")
SITES = ("huggingface.co", "hf.co", "github.com", "githubusercontent.com")


# ------------------------------------------------------------------------------------------------ paths
def local_path(p) -> str:
    """a full path, cleaned up. Network addresses (\\\\server\\share) are refused before they are touched: Windows signs in to
    such a server by itself, so a workflow from someone else could send it the user's login. A mapped drive (Z:\\) is fine."""
    p = str(p).strip().strip('"').strip()
    if not p or "\0" in p:
        raise ValueError("That isn't a path")
    if sys.platform == "win32" and p.replace("/", "\\").startswith("\\\\"):
        raise ValueError(f"Network addresses can't be used: {p}. Give the network folder a drive letter in Windows first.")
    if not os.path.isabs(p):
        raise ValueError(f"Not a full path: {p}")
    return os.path.abspath(p)


def inside(p: str, root: str) -> bool:
    p, root = (os.path.normcase(os.path.abspath(x)) for x in (p, root))     # links the user made themselves are fine
    try:
        return os.path.commonpath([p, root]) == root
    except ValueError:                                                  # different drives
        return False


def comfy_file(name: str) -> str:
    """a name such as clip.mp4 or sub/clip.mp4 [output] -> its path, never outside ComfyUI's input, output and temp folders"""
    p = os.path.abspath(folder_paths.get_annotated_filepath(str(name)))
    roots = (folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory())
    if not any(inside(p, r) for r in roots):
        raise ValueError(f"Not in ComfyUI's folders: {name}")
    return p


def show_folder(p: str) -> None:
    """the folder in the file manager. The file manager itself is started, never what the path points at."""
    p = local_path(p)
    if not os.path.isdir(p):
        raise ValueError(f"Folder not found: {p}")
    if sys.platform == "win32":
        exe = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe")
        subprocess.Popen(f'"{exe}" "{p}"')                              # quoted by hand: Explorer splits at commas otherwise
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-a", "Finder", p])
    else:
        subprocess.Popen(["xdg-open", p])


# ------------------------------------------------------------------------------------------------ requests
def loopback(host: str | None) -> bool:
    """localhost, 127.x.x.x or ::1 as written. Names aren't looked up: any website's name can be made to point here."""
    host = (host or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def own_browser(request) -> bool:
    """does this request come from ComfyUI's own page, in a browser on this computer?"""
    h = request.headers
    try:
        host = urllib.parse.urlsplit("//" + h.get("Host", ""))
        if not loopback(request.remote) or not loopback(host.hostname) or any(k in h for k in FORWARDED):
            return False
        if h.get("Sec-Fetch-Site", "none") not in ("same-origin", "none"):
            return False
        return "Origin" not in h or urllib.parse.urlsplit(h["Origin"]).netloc.lower() == host.netloc.lower()
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------ downloads
def _allowed(url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    return u.scheme == "https" and any(host == s or host.endswith("." + s) for s in SITES)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed(newurl):
            raise ValueError("The server sent the download to an unknown site. Use the download page instead.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(req: urllib.request.Request, timeout: float, context):
    """urlopen for the model sites only, redirects included"""
    if not _allowed(req.full_url):
        raise ValueError("Unknown download site")
    return urllib.request.build_opener(_Redirects, urllib.request.HTTPSHandler(context=context)).open(req, timeout=timeout)
