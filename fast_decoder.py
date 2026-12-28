"""The stock MiniMax H3 video VAE with its decoder in INT8 + ConvRot, made from the normal fp16 file while it loads, so
there is no second file to download. ComfyUI's own quantized VAE path runs it (Comfy Kitchen's INT8 kernels).

Only the ViT decoder's big linear layers change, and only blocks 0..31: head C merges its LoRA into blocks 32..35
(head_c.py), and those stay fp16 with the encoder, norms, biases and in / out layers."""
from __future__ import annotations

import json
import logging
import re

import torch

LOG = logging.getLogger("h3_depth")
BLOCKS, GROUP = 32, 256
LAYER = re.compile(r"(decoder\.transformer_blocks\.(\d+)\.(?:attn\.to_qkv|attn\.to_out|ff\.w1|ff\.w2)\.)weight")


def why_not() -> str:
    """'' when this ComfyUI and graphics card can run the INT8 decoder, else the reason."""
    try:
        import comfy.ldm.modules.attention as cattn
        import comfy.model_management as mm
        import comfy.ops
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout  # noqa: F401
    except ImportError as e:
        return f"this ComfyUI is too old ({e})"
    if not hasattr(comfy.ops, "linear_input_act") or not hasattr(comfy.ops, "mixed_precision_ops"):
        return "this ComfyUI is too old"
    if not getattr(cattn, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", False):
        return "Comfy Kitchen's INT8 attention is not available"
    dev = mm.vae_device()
    if dev.type != "cuda" or (hasattr(mm, "supports_int8_compute") and not mm.supports_int8_compute(dev)):
        return "the graphics card does not support it"
    return ""


def load_vae(path: str):
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as INT8
    sd, meta = comfy.utils.load_torch_file(path, return_metadata=True)
    conf = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}).encode()
    dev, n = mm.vae_device(), 0
    for k in [k for k in sd if (m := LAYER.fullmatch(k)) and int(m[2]) < BLOCKS]:
        if k[:-6] + "comfy_quant" in sd:
            continue                                            # already a quantized file
        q, p = INT8.quantize(sd[k].to(dev, torch.float32), per_channel=True, convrot=True, convrot_groupsize=GROUP)
        sd[k] = q.cpu()
        sd[k[:-6] + "weight_scale"] = p.scale.float().cpu()
        sd[k[:-6] + "comfy_quant"] = torch.tensor(list(conf), dtype=torch.uint8)
        n += 1
    vae = comfy.sd.VAE(sd=sd, metadata=meta)
    vae.throw_exception_if_invalid()
    LOG.info("H3 depth: decoder running in INT8 (%d layers converted)", n)
    return vae
