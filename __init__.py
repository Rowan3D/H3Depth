"""H3 depth tools: MiniMax H3 video depth (the depth LoRA, 1 step) for videos of any length, in five nodes, and the
H3Depth app node (app_node.py + web/), which does all of it in one for App Mode, for single videos and folders.

  H3 Depth Model Loader    model + depth LoRA (+ its latent continuity module) + VAE + head C token depth head
  H3 Load Video            a video from ComfyUI's input folder (upload) or any path, time range, frame rate
  H3 Video Depth (long)    window by window with the latent tail carried over; 16-bit depth master
  H3 Save Depth            16-bit FFV1 / 16-bit PNG frames / 8-bit preview / RGB | depth compare, with audio
  H3 Save 3D               stereo (stretched or Rowan inpaint), with audio

11-26 cleanup: only the current method is left (see nodes_video.py). The older short-clip nodes (H3 Depth to Grey,
Save Depth 16-bit, H3 Latent Continuity, H3 Depth Decode with the conv head, H3 Depth Edge Refine) were removed; their
work is done inside the five nodes above.

Install: copy this folder into ComfyUI/custom_nodes and restart. Needs ffmpeg (PATH or C:/ffmpeg/bin), PyAV, numpy
and Pillow (ComfyUI ships the last three).
"""
from __future__ import annotations

import logging
import os

import torch

import folder_paths


class _LatentContinuity(torch.nn.Module):
    """Same layout as musubi's networks/lora_minimax_h3.H3LatentContinuity."""

    def __init__(self, width: int, channels: int = 24) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv3d(channels, width, (1, 3, 3), padding=(0, 1, 1))
        self.conv2 = torch.nn.Conv3d(width, channels, (1, 3, 3), padding=(0, 1, 1))

    def forward(self, x):
        return self.conv2(torch.nn.functional.gelu(self.conv1(x)))


folder_paths.add_model_folder_path("depth_heads", os.path.join(folder_paths.models_dir, "depth_heads"))
_HEADS = {}  # path -> (mtime, head): kept between runs like a loaded model


def _load_head(path):
    """a head C token head (head_c.py, metadata kind=head_c) from models/depth_heads"""
    from safetensors import safe_open

    from .head_c import load_head_c
    mtime = os.path.getmtime(path)
    if path not in _HEADS or _HEADS[path][0] != mtime:
        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
            sd = {k: f.get_tensor(k) for k in f.keys()}
        if meta.get("kind") != "head_c":
            raise ValueError(f"{os.path.basename(path)} is not a head C token head (kind={meta.get('kind')})")
        _HEADS[path] = (mtime, load_head_c(meta, sd))
    return _HEADS[path][1]


from .app_node import H3DepthApp  # noqa: E402
from .nodes_video import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

for _kind in ("depth_heads", "rowan_inpaint", "h3_auto3d"):  # so people who download by hand find the folders
    try:
        if not any(os.path.isdir(p) for p in folder_paths.get_folder_paths(_kind)):
            os.makedirs(os.path.join(folder_paths.models_dir, _kind), exist_ok=True)
    except OSError as _e:                                    # a read-only models folder must not stop the nodes
        logging.getLogger("h3_depth").warning("[H3 depth] could not make models/%s: %s", _kind, _e)

NODE_CLASS_MAPPINGS["H3DepthApp"] = H3DepthApp
NODE_DISPLAY_NAME_MAPPINGS["H3DepthApp"] = "H3Depth"
WEB_DIRECTORY = "./web"
try:
    from . import app_routes  # noqa: E402, F401 - the panel's file browser, thumbnails and drag and drop
except Exception as e:  # noqa: BLE001 - the nodes work without the panel's routes
    logging.getLogger("h3_depth").warning("H3 depth: the app panel's routes did not load (%s)", e)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
