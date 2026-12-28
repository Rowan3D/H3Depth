"""Long-video depth with MiniMax H3 + the depth LoRA, segment by segment, nothing kept but a latent tail.

Windows. H3 videos are 17k+5 frames = 5k+2 latents: latent i covers 1 frame when i % 5 == 0, else 4. A window that
starts 17*m frames into the video therefore has the same latent grid as the whole video from latent 5*m on. Each window
after the first starts `ctx` latents (ctx = 5j+2: 2, 7, 12 ...) before the previous window's end: those latents are the
previous window's own output latents, put in place at the start of the new window and kept clean (H3's denoise mask:
preserved rows run at the condition timestep and come back unchanged), so the model continues the depth it already
drew at the same scale. Only the latents after them are new; nothing is generated, decoded or written twice.

Decoding. The H3 video decoder works on chunks of 7 latents (5 new + 2 overlap), blending 5 frames between chunks.
StreamDecoder runs exactly those chunks as the latents arrive and carries the 5-frame blend across windows, so the
output is identical to decoding the whole video's latent stream at once, while holding only 2 latents and 5 frames.

The RGB guide (Add Guide at frame 0) is each window's own frames; the prompt's conditioning is computed once and cached
on disk (the 32B text encoder never needs loading again for the trained caption).
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from fractions import Fraction

import numpy as np
import torch

import comfy.model_management as mm
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import folder_paths
import node_helpers

from . import video_io

LOG = logging.getLogger("h3_depth")
PROMPT = "A grayscale depth map of the scene. Near surfaces are bright, far surfaces are dark."
FPS = 24
AUDIO_LATENT_FPS = 40
COND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cond_cache")


# ------------------------------------------------------------------------------------------- conditioning cache
def cond_cache_path(prompt: str, clip_name: str) -> str:
    key = hashlib.sha1(f"{clip_name}\n{prompt}".encode()).hexdigest()[:16]
    return os.path.join(COND_DIR, f"h3_cond_{key}.pt")


def _to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().to("cpu")
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    return x


def text_conditioning(prompt: str, clip_name: str, clip_type: str = "minimax") -> list:
    """The prompt's conditioning exactly as MiniMax H3 Reference to Video makes it with no references, from the disk
    cache (made once with the text encoder, which is then unloaded)."""
    path = cond_cache_path(prompt, clip_name)
    if os.path.isfile(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    import nodes
    LOG.info("[H3 depth] encoding the prompt once with %s (cached afterwards in %s)", clip_name, COND_DIR)
    clip = nodes.CLIPLoader().load_clip(clip_name, type=clip_type)[0]
    tokens = clip.tokenize(prompt, minimax_ref_items=[])
    cond = _to_cpu(clip.encode_from_tokens_scheduled(tokens))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    os.makedirs(COND_DIR, exist_ok=True)
    torch.save(cond, path + ".tmp")
    os.replace(path + ".tmp", path)
    return cond


# ----------------------------------------------------------------------------------------------- geometry
def processing_size(w: int, h: int, long_side: int) -> tuple[int, int]:
    """(W, H), multiples of 32, longest side ~long_side, aspect kept to within rounding (stretched, never cropped, so
    the depth lines up with the whole source frame)."""
    s = long_side / max(w, h)
    return max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)


def latent_t(frames: int) -> int:
    return 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2


def frames_of(lat: int) -> int:
    return 5 + 17 * ((lat - 2) // 5)


# ------------------------------------------------------------------------------------------- latent packing
def _box(g: np.ndarray, r: int) -> np.ndarray:
    c = np.cumsum(np.cumsum(np.pad(g, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


class MotionMeter:
    """How much of a frame pair's fine detail a latent cannot carry: the share of 32 px blocks (at a 1024 long side)
    whose detail has no match within +-16 px in the next frame (best match error > 0.7 x the block's own detail).
    Pans and objects that move less than that match; sparks, rain, debris and very fast motion do not. Works on a
    256 px max-pooled detail image (small bright things survive the pooling), ~15 ms per frame on the CPU.
    Measured medians: still clips ~0, Spring 0.01, rain of stones 0.07, ball mixer 0.08, store walk-through 0.22,
    fast driving 0.44, sparks clip 0.51, fast aerial sweep 0.87."""
    B, R = 8, 4

    def __init__(self, width: int, height: int):
        self.s = max(1, max(width, height) // 256)

    def detail(self, frame: np.ndarray) -> np.ndarray:
        s, (H, W) = self.s, frame.shape[:2]
        g = frame[:H // s * s, :W // s * s].astype(np.float32).mean(2) / 255.0
        g = g.reshape(H // s, s, W // s, s).max((1, 3))
        return g - _box(g, 2)

    def unmatched(self, a: np.ndarray, b: np.ndarray) -> float:
        B, R = self.B, self.R
        hb, wb = (a.shape[0] - 2 * R) // B, (a.shape[1] - 2 * R) // B
        A = a[R:R + hb * B, R:R + wb * B]
        best = np.full((hb, wb), np.inf, np.float32)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                d = np.abs(A - b[R + dy:R + dy + hb * B, R + dx:R + dx + wb * B]).reshape(hb, B, wb, B).mean((1, 3))
                np.minimum(best, d, out=best)
        detail = np.abs(A).reshape(hb, B, wb, B).mean((1, 3))
        return float((best > 0.7 * (detail + 0.01)).mean())


class PackedReader:
    """Lays the source frames onto the latent grid so a latent holds fewer different frames. The grid repeats every 17
    frames as 1 + 4 + 4 + 4 + 4 frames per latent. per_latent 4 is the plain video; 2 puts 2 source frames (twice each)
    in every 4-frame latent; 1 puts one source frame in it 4 times, as the padding after a video's last frame does.
    Fast small motion that one latent cannot hold 4 times over (sparks, rain, debris) then survives, for 17/9 = 1.9x
    or 17/5 = 3.4x the frames. keep[p] is True for the one copy of each source frame that is written out: the copy
    farthest from the latent's other source frame (per_latent 2), or an inner copy (per_latent 1).
    per_latent 0 = auto: each 4-frame latent picks 4, 2 or 1 from the MotionMeter score of the 4 frames it would hold
    at 4 (score >= lo / sensitivity -> 2, >= hi / sensitivity -> 1); a tighter packing is kept until `hold` source
    frames after it was last needed, so short gaps inside a burst do not switch back and forth. used[n] counts the
    source frames done at n per latent (not the 1-frame first latent of each 17 frames)."""
    LO, HI = 0.05, 0.35

    def __init__(self, reader, per_latent: int, width: int = 0, height: int = 0, sensitivity: float = 1.0,
                 hold: int = 8):
        self.reader, self.per = reader, per_latent
        self.meter = MotionMeter(width, height) if per_latent == 0 else None
        self.lo, self.hi = self.LO / sensitivity, self.HI / sensitivity
        self.hold, self.level, self.done, self.needed_at = hold, 4, 0, 0
        self.keep: list[bool] = []
        self.per_of: list[int] = []        # per packed frame: source frames in its latent (0: the grid's 1-frame latent)
        self.queue: list[np.ndarray] = []
        self.ahead: list[tuple[np.ndarray, np.ndarray | None]] = []    # source frames read but not yet placed
        self.eof = False
        self.used = {4: 0, 2: 0, 1: 0}

    def _fill(self, n: int):
        while len(self.ahead) < n and not self.eof:
            f = self.reader.read()
            if f is None:
                self.eof = True
            else:
                self.ahead.append((f, self.meter.detail(f) if self.meter else None))

    def _auto_level(self) -> int:
        self._fill(4)
        d = [x[1] for x in self.ahead[:4]]
        score = max((self.meter.unmatched(d[i], d[i + 1]) for i in range(len(d) - 1)), default=0.0)
        want = 1 if score >= self.hi else 2 if score >= self.lo else 4
        if want <= self.level or self.done - self.needed_at >= self.hold:
            self.level, self.needed_at = want, self.done
        return self.level

    def read(self) -> np.ndarray | None:
        if not self.queue:
            slot = len(self.keep) % 17
            if slot == 0:
                per = 4
            elif (slot - 1) % 4 == 0:                               # the first frame of a 4-frame latent
                per = self.per or self._auto_level()
                self.slot_per = per
            else:
                per = self.slot_per
            self._fill(1)
            if not self.ahead:
                return None
            f = self.ahead.pop(0)[0]
            n = 1 if slot == 0 else 4 // per
            pick = 2 if n == 4 else (0 if n == 1 or (slot - 1) % 4 == 0 else 1)
            self.queue = [f] * n
            self.keep.extend(i == pick for i in range(n))
            self.per_of.extend([0 if slot == 0 else per] * n)
            if slot:
                self.used[per] += 1
            self.done += 1
        return self.queue.pop(0)

    def close(self):
        self.reader.close()


# ------------------------------------------------------------------------------------------------ graphics memory
def make_room(need: float, user=None) -> None:
    """Move other models' weights off the card (they stay in RAM) until `need` bytes, what `user` (a model patcher) still
    has to load and ComfyUI's usual reserve are free. ComfyUI's dynamic VRAM makes room on demand, but on a card that is
    nearly full Windows then spills into system RAM first, and that step runs 3 to 6 times slower (12-26)."""
    dev = mm.get_torch_device()
    if dev.type != "cuda":
        return
    need += mm.extra_reserved_memory()
    if user is not None:
        need += max(0, user.model_size() - user.loaded_size())
    for lm in list(mm.current_loaded_models):
        m = lm.model
        if m is None or m is user or not getattr(m, "is_dynamic", lambda: False)() or m.load_device != dev:
            continue                                            # the old way of loading frees memory by itself
        short = need - mm.get_free_memory(dev)
        if short > 0 and m.loaded_size() > 0:
            m.partially_unload(m.offload_device, min(short, m.loaded_size()))


def free_ram_copies(*patchers) -> None:
    """Drop the RAM copies ComfyUI's dynamic VRAM keeps of these models' weights. They only ever grow (up to 40 % of the
    PC's memory) and stay until it is almost full; the next video makes the ones it needs again, which costs
    2-6 s per video (12-27; 43 GB in use between videos before, 30 GB now)."""
    try:
        pinned = [p for p in patchers if getattr(p, "is_dynamic", lambda: False)()]
        if not pinned:
            return
        mm.sync_all_offload_streams()                           # nothing may still be on its way to the card
        for p in pinned:
            p.partially_unload_ram(1 << 62)
    except (AttributeError, KeyError, TypeError) as e:          # another ComfyUI version: it only saves memory
        LOG.debug("[H3 depth] RAM copies not freed: %s", e)


# -------------------------------------------------------------------------------------------- streaming decode
class StreamDecoder:
    """Decode an H3 latent stream (5K+2 latents in all) chunk by chunk as it arrives: the same chunks, overlaps and
    blends as MiniMaxH3VideoVAE.decode_temporal, so the frames equal a single decode of the whole stream."""

    def __init__(self, vae, head=None, head_dtype=torch.bfloat16):
        self.vae, self.fsm = vae, vae.first_stage_model
        f = self.fsm
        need = ("tokens_chunk_size", "token_overlap", "vae_ratio_t", "frame_pre_padding", "frame_overlap",
                "_adaptive_decode", "_finalize_pixels", "blend")
        missing = [a for a in need if not hasattr(f, a)]
        if missing or getattr(f, "noncausal", False):
            raise ValueError("H3 depth: this needs the stock MiniMax H3 video VAE (chunked ViT decoder); "
                             f"missing {missing}" if missing else "the Sol (non-causal) decoder is not supported")
        self.chunk = f.tokens_chunk_size                       # 5
        self.span = f.tokens_chunk_size + f.token_overlap      # 7
        self.cut = f.tokens_chunk_size * f.vae_ratio_t         # 20 decoded frames before the held-back part
        self.buf = None                                        # latents not yet consumed (decoder space)
        self.overlap = None                                    # last chunk's held-back frames (raw decoder output)
        self.head, self.head_dtype = head, head_dtype
        self.head_c = getattr(head, "kind", None) == "head_c"   # token head C: side channels ride next to the latent
        self.total_in = 0

    def _decode_chunk(self, z):
        import types
        dec = self.fsm.decoder
        if self.head_c:
            pqc = self.fsm.post_quant_conv
            dec.forward = types.MethodType(self.head.decoder_forward(), dec)
            # the VAE's tiles and chunks cut the side channels with the latent; post_quant_conv sees only the latent
            self.fsm._decode_pixels = lambda zz: dec(torch.cat([pqc(zz[:, :24]), zz[:, 24:]], dim=1))
            try:
                return self.fsm._adaptive_decode(z)
            finally:
                del dec.forward
                del self.fsm._decode_pixels
        if self.head is not None:
            from .depth_head import run_head
            import comfy.ldm.minimax.vae as h3vae
            import comfy.ops
            head, hd = self.head, self.head_dtype

            def forward(self_, x):
                B, C, T, H, W = x.shape
                h = self_.x_embedder(x.flatten(2).transpose(1, 2))
                n = h.shape[1]
                h = torch.cat([h, comfy.ops.cast_to_input(self_.register_tokens, h).expand(B, -1, -1),
                               torch.zeros_like(h[:, 0:1, :])], dim=1)
                ids = self_._token_ids(T, H, W, x.device, x.dtype).expand(B, -1, -1)
                ids = torch.cat([ids, torch.zeros((B, 1 + self_.num_register_tokens, 3), device=x.device,
                                                  dtype=ids.dtype)], dim=1)
                rope = self_.pos_embed(ids)
                for block in self_.transformer_blocks:
                    h = block(h, rope)
                tokens = self_.norm_out(h)[:, :n]
                stock = h3vae.unpatchify(self_.proj_out(tokens), B, T, H, W, self_.out_channels, self_.patch_size_t,
                                         self_.patch_size)
                return run_head(head.to(x.device), tokens, stock, T, H, W, dtype=hd)

            dec.forward = types.MethodType(forward, dec)
        try:
            return self.fsm._adaptive_decode(z)
        finally:
            if self.head is not None:
                del dec.forward

    @torch.inference_mode()
    def push(self, z_norm: torch.Tensor, side: torch.Tensor | None = None) -> list[torch.Tensor]:
        """z_norm: normalised latents [1, 24, t, h, w] (as the sampler gives them); side: head C's side channels for
        the same latents [1, S, t, h, w]. -> finished frames, each a list element [1, 3, n, H, W] float32 0..1 on the
        CPU."""
        f = self.fsm
        mean = f.latents_mean.view(1, -1, 1, 1, 1)
        std = f.latents_std.view(1, -1, 1, 1, 1)
        z = z_norm.to(device=self.vae.device, dtype=self.vae.vae_dtype)
        z = z * std.to(z) + mean.to(z)
        if self.head_c:
            if side is None or side.shape[2:] != z.shape[2:]:
                raise RuntimeError(f"H3 head C: side channels {None if side is None else tuple(side.shape)} do not "
                                   f"match the latents {tuple(z.shape)}")
            z = torch.cat([z, side.to(z)], dim=1)
        self.buf = z if self.buf is None else torch.cat([self.buf, z], dim=2)
        self.total_in += z_norm.shape[2]
        out = []
        if self.buf.shape[2] >= self.span:
            make_room(4e9, self.vae.patcher)                    # activations, head C and its merged blocks: ~3 to 3.8 GB
        while self.buf.shape[2] >= self.span:
            dec = self._decode_chunk(self.buf[:, :, :self.span])
            first = dec[:, :, :self.cut][:, :, f.frame_pre_padding:]
            held = dec[:, :, self.cut:][:, :, f.frame_pre_padding:]
            if self.overlap is not None:
                first = f.blend(self.overlap, first, f.frame_overlap, dim=-3)
            out.append(f._finalize_pixels(first.float()).cpu())
            self.overlap = held.contiguous()
            self.buf = self.buf[:, :, self.chunk:]
            del dec
        return out

    @torch.inference_mode()
    def finish(self) -> list[torch.Tensor]:
        if self.buf is not None and self.buf.shape[2] != self.span - self.chunk:
            LOG.warning("[H3 depth] stream ended with %d latents left (expected 2)", self.buf.shape[2])
        out = [self.fsm._finalize_pixels(self.overlap.float()).cpu()] if self.overlap is not None else []
        self.overlap = self.buf = None
        return out


# ------------------------------------------------------------------------------------------------ the RGB guide
# 11-23 sanity check: the depth LoRAs were trained (and are evaluated, batch_depth.py) on guides encoded the way
# scripts/cache_mix.sh caches them: musubi's encoder with H3_VAE_TILE=1024, i.e. untiled up to 400k px and in
# full-height strips (<= 240k px each) above that, and as Ref2VA references: the posterior SAMPLED with a fixed seed-42
# noise and rounded to fp16. ComfyUI's vae.encode instead tiles at 256 px (the encoder's GroupNorm then sees per-tile
# statistics) and returns the posterior mean: 17% (RMS of the latent signal) away from the trained guide on a 512x288
# test clip. Since 11-26 the guide is always encoded the trained way (guide_moments_trained + guide_from_moments).


def _split_tiles(length: int, tile: int, min_overlap: int, ratio: int = 16):
    """musubi MiniMaxH3VideoEncoderModel._split_tiles (the released recipe), with the tile size as a parameter."""
    if tile >= length:
        return [0], [length], []
    n = math.ceil(length / tile)
    while tile * n - min_overlap * (n - 1) < length:
        n += 1
    overlaps = [min_overlap] * (n - 1)
    remaining = tile * n - sum(overlaps) - length
    for i in range(remaining // ratio):
        overlaps[i % (n - 1)] += ratio
    starts = [0]
    for o in overlaps:
        starts.append(starts[-1] + tile - o)
    return starts, [tile] * n, overlaps


def _encode_clip_trained(fsm, clip: torch.Tensor) -> torch.Tensor:
    """One normalized 17-frame clip [1, 3, 17, H, W] -> moments [1, 48, 5, H/16, W/16], tiled like musubi's encoder at
    H3_VAE_TILE=1024: untiled up to 400k px, else full-height strips of at most 240k px with 64 px overlaps."""
    h, w = clip.shape[-2:]
    th = tw = 1024
    if th * tw > 400_000 and h * w > 400_000:
        th = min(th, h)
        tw = min(tw, max(256, 240_000 // th // 64 * 64))
    ys, yl, yo = _split_tiles(h, th, 64)
    xs, xl, xo = _split_tiles(w, tw, 64)
    rows = [[fsm._encode_moments(clip[..., y:y + a, x:x + b]) for x, b in zip(xs, xl)] for y, a in zip(ys, yl)]
    lyo, lxo = [o // 16 for o in yo], [o // 16 for o in xo]
    out_rows = []
    for i, row in enumerate(rows):
        out_row = []
        for k, tile in enumerate(row):
            if i:
                tile = fsm.blend(rows[i - 1][k], tile, lyo[i - 1], dim=-2)
            if k:
                tile = fsm.blend(row[k - 1], tile, lxo[k - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., :-lyo[i], :]
            if k < len(row) - 1:
                tile = tile[..., :, :-lxo[k]]
            out_row.append(tile)
        out_rows.append(torch.cat(out_row, dim=-1))
    return torch.cat(out_rows, dim=-2)


@torch.inference_mode()
def guide_moments_trained(vae, frames: torch.Tensor, drop: bool = True) -> torch.Tensor:
    """frames [T, H, W, 3] float 0..1 -> raw posterior moments [1, 48, lt, H/16, W/16] (float32, intermediate device),
    17-frame chunks encoded independently (last chunk padded with its last frame), the last 3 rows dropped (drop=True)
    as the released encoder does."""
    fsm = vae.first_stage_model
    T, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
    th = H if H * W > 400_000 else max(H, 1024)
    tw = min(1024, max(256, 240_000 // min(1024, H) // 64 * 64)) if H * W > 400_000 else max(W, 1024)
    need = vae.memory_used_encode((1, 3, 17, min(th, H), min(tw, W)), vae.vae_dtype)
    make_room(need, vae.patcher)
    mm.load_models_gpu([vae.patcher], memory_required=need, force_full_load=getattr(vae, "disable_offload", False))
    dev, dt = vae.device, vae.vae_dtype
    x = frames.movedim(-1, 0).unsqueeze(0)                                  # [1, 3, T, H, W]
    out = []
    for i in range(math.ceil(T / 17)):
        clip = x[:, :, 17 * i:17 * (i + 1)]
        if clip.shape[2] < 17:
            clip = torch.cat([clip, clip[:, :, -1:].repeat(1, 1, 17 - clip.shape[2], 1, 1)], dim=2)
        clip = fsm._normalize_pixels((clip * 2.0 - 1.0).to(dev, dt))
        out.append(_encode_clip_trained(fsm, clip).float().to(mm.intermediate_device()))
    m = torch.cat(out, dim=2)
    return m[:, :, :-3] if drop else m


def guide_from_moments(fsm, moments: torch.Tensor, sample: bool) -> torch.Tensor:
    """Ref2VA reference recipe (musubi encode_reference): mean + exp(logvar / 2) * N(0, 1) from a fixed seed-42 draw of
    the whole window's shape, rounded to fp16, then normalized. sample=False: the mean."""
    mean, logvar = moments.float().chunk(2, dim=1)
    if sample:
        noise = torch.randn(mean.shape[1:], generator=torch.Generator(device="cpu").manual_seed(42), dtype=torch.float32)
        mean = (mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * noise.to(mean.device)).to(torch.float16).float()
    lm = fsm.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    ls = fsm.latents_std.view(1, -1, 1, 1, 1).to(mean)
    return (mean - lm) / ls


# ------------------------------------------------------------------------------------------------ the model
def check_finite(stage: str, t: torch.Tensor) -> None:
    """NaN / inf in any stage would be written as black depth: stop with the stage and GPU named instead."""
    if not torch.isfinite(t).all():
        gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no CUDA GPU"
        raise RuntimeError(f"H3 depth: the {stage} gave NaN/inf values on {gpu} (torch {torch.__version__})")


def apply_lcm(lcm, z: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    if lcm is None or strength == 0:
        return z
    dev = mm.get_torch_device()
    with torch.inference_mode():
        v = z.to(dev, torch.float32)
        return (v + strength * lcm.to(dev)(v)).to(z.dtype).cpu()


def sample_window(pipe: dict, frames: torch.Tensor, ctx: torch.Tensor | None, seed: int, soft: int = 0,
                  guide_prefix: torch.Tensor | None = None, say=lambda what: None) -> tuple[torch.Tensor, torch.Tensor]:
    """frames: [T, H, W, 3] float 0..1 (T = 17k+5) at the processing size; ctx: [1, 24, c, h, w] latents to keep at
    the window's start, or None; soft: how many of the context's last latents are partly redrawn (denoise mask
    ramping from kept towards new: H3 runs such a row at sigma = mask and blends its result with the given latent by
    the mask). guide_prefix: the guide latents of the window's first 17*q frames (5q latents) from the previous window:
    the encoder works on independent 17-frame chunks, so cat(prefix, encode(frames[17q:])) == encode(frames) exactly.
    say: told what is being done. -> (the window's video latents [1, 24, 5k+2, h, w] CPU float32, its guide latents)."""
    from comfy_extras.nodes_custom_sampler import Guider_Basic
    vae, model = pipe["vae"], pipe["model"]
    T, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
    lt = latent_t(T)
    t0 = time.perf_counter()
    # the RGB guide (aligned at frame 0) as the training caches hold it (see above); the window's raw moments are kept
    # (and handed back as `guide`, 48 channels) so the next window reuses the shared chunks and still draws its own
    # posterior noise over its whole shape, as every training clip did
    say("Encoding")
    dev0 = mm.intermediate_device()
    if guide_prefix is not None and guide_prefix.shape[2] > 0:
        q = guide_prefix.shape[2] // 5
        moments = torch.cat([guide_prefix.to(dev0), guide_moments_trained(vae, frames[17 * q:])], dim=2)
    else:
        moments = guide_moments_trained(vae, frames)
    check_finite("guide encode (VAE encoder)", moments)
    z_guide = guide_from_moments(vae.first_stage_model, moments, True)
    guide_state = moments
    t1 = time.perf_counter()
    say("Depth model")
    dev = mm.intermediate_device()
    video = torch.zeros([1, 24, lt, H // 16, W // 16], device=dev)
    audio = torch.zeros([1, 32, 2, round(T / FPS * AUDIO_LATENT_FPS)], device=dev)
    noise_mask = None
    ctx_shift = None
    if ctx is not None and ctx.shape[2] > 0:
        c = ctx.shape[2]
        # 11-21 drift fix: the model was trained to continue a context of finished (LCM-corrected) latents, but the
        # windows hand over raw sampler latents (the LCM runs only before decoding). It then re-adds the correction
        # every window and the edge contrast builds up. So the model is shown ctx + LCM(ctx); the rows it keeps are
        # mapped back to the raw space below, so nothing is ever corrected twice.
        ctx_in = ctx
        if pipe.get("lcm") is not None:
            ctx_in = apply_lcm(pipe["lcm"], ctx, pipe.get("lcm_strength", 1.0)).float()
            ctx_shift = (ctx_in.float() - ctx.float())
        video[:, :, :c] = ctx_in.to(dev, video.dtype)
        vm = torch.ones([1, 1, lt, H // 16, W // 16], device=dev)
        vm[:, :, :c] = 0.0
        for i in range(soft):                                          # e.g. soft 3: 0.25, 0.5, 0.75
            vm[:, :, c - soft + i] = (i + 1) / (soft + 1)
        noise_mask = comfy.nested_tensor.NestedTensor((vm, torch.ones([1, 1, 2, audio.shape[-1]], device=dev)))
    latent = comfy.nested_tensor.NestedTensor((video, audio))
    positive = node_helpers.conditioning_set_values(pipe["cond"], {"minimax_keyframes": [
        {"resolved_frame_index": 0, "latent": z_guide}]})
    guider = Guider_Basic(model)
    guider.set_conds(positive)
    sampler = comfy.samplers.sampler_object("euler")
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", 1).cpu()
    noise = comfy.sample.prepare_noise(latent, seed)
    if getattr(pipe.get("head"), "kind", None) == "head_c":     # head C reads the DiT's final hidden states
        from .head_c import TokenCapture
        with TokenCapture(model) as cap:
            out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=noise_mask, disable_pbar=True, seed=seed)
        pipe["_tokens"] = cap.tokens(lt, H // 32, W // 32)
        check_finite("MiniMax H3 model's hidden states (DiT)", pipe["_tokens"])
    else:
        out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=noise_mask, disable_pbar=True, seed=seed)
    t2 = time.perf_counter()
    pipe.setdefault("timing", {}).setdefault("encode_s", 0.0)
    pipe["timing"]["encode_s"] += t1 - t0
    pipe["timing"]["sample_s"] = pipe["timing"].get("sample_s", 0.0) + t2 - t1
    v = out.unbind()[0] if getattr(out, "is_nested", False) else out
    v = v.float().cpu()
    check_finite("sampled latents (DiT)", v)
    if ctx_shift is not None:                                         # kept share of each context row: 1 - mask
        c = ctx_shift.shape[2]
        v[:, :, :c] -= (1.0 - vm[:, :, :c].float().cpu()) * ctx_shift
    return v, guide_state


def upscale_pass(net, path1: str, out_path: str, src: dict, fps: Fraction, W: int, H: int, n: int, progress=None,
                 t_start: float = 0.0) -> None:
    """The 2x pass: the 1x depth master (path1, W x H, n frames) + the source read again at 2W x 2H -> out_path (2x).
    Unloads ComfyUI's models first so the 2x head has the GPU to itself. Deletes path1 when done; on an error keeps it
    (the finished 1x depth) and says where."""
    from .head_2x import Upscaler2x
    OW, OH = 2 * W, 2 * H
    mm.unload_all_models()
    mm.soft_empty_cache()
    dev = mm.get_torch_device()
    d1 = video_io.FrameReader(path1, W, H, scale=False, gray16=True)
    rgb2 = video_io.FrameReader(src["path"], OW, OH, start=src["start"], duration=src["duration"],
                                fps=fps if src.get("resample") else None,
                                scale_flags="area" if OW <= src["width"] else "bicubic")
    writer = video_io.VideoWriter(out_path, OW, OH, fps, kind="ffv1_gray16")
    done = [0]
    t0 = time.perf_counter()

    def sink(g):
        writer.put((g.clamp(0, 1) * 65535.0 + 0.5).to(torch.int32).numpy().astype(np.uint16))
        done[0] += 1
        if progress is not None and (done[0] % 8 == 0 or done[0] == n):
            progress(done[0], n, {"stage": "2x", "elapsed_s": time.perf_counter() - t0, "total_s": time.perf_counter() - t_start})

    LOG.info("[H3 depth] 2x pass: %d frames %dx%d -> %dx%d (models unloaded)", n, W, H, OW, OH)
    try:
        ups = Upscaler2x(net, sink, dev, block=4, chunk=1)
        last = None
        for i in range(n):
            f1 = d1.read()
            if f1 is None:
                raise RuntimeError(f"2x pass: the 1x depth ended at frame {i} of {n}")
            f2 = rgb2.read()
            if f2 is None:                                  # should not happen: same range and fps as the 1x pass
                if last is None:
                    raise RuntimeError("2x pass: could not read the source frames at 2x")
                LOG.warning("[H3 depth] 2x pass: the source ended early at frame %d; reusing its last frame", i)
                f2 = last
            last = f2
            ups.push(torch.from_numpy(f1.astype(np.float32)).div_(65535.0), f2)
        ups.finish()
        writer.close()
    except BaseException as e:
        writer.abort()
        d1.close()
        rgb2.close()
        if isinstance(e, Exception):
            raise RuntimeError(f"2x pass failed ({e}); the finished 1x depth is kept at {path1}") from e
        raise
    d1.close()
    rgb2.close()
    net.to("cpu")
    os.remove(path1)
    LOG.info("[H3 depth] 2x pass: %d frames in %.1f s", done[0], time.perf_counter() - t0)


def run_depth(pipe: dict, src: dict, long_side: int, window_frames: int, ctx_latents: int, seed: int,
              out_path: str, progress=None, blend: int = 3, per_latent: int = 4, sensitivity: float = 1.0,
              ) -> dict:
    """Depth of the whole source range, written as 16-bit grey FFV1 (out_path, at the processing size) frame by frame.
    src: from the Load Video node. blend: the context's last `blend` latents are a soft hand-over - held back from the
    output, partly redrawn by the next window on a ramp, and output from there (each latent still output once).
    per_latent: source frames per 4-frame latent (4, 2 or 1; 0 = auto by motion, with sensitivity; see
    PackedReader); windows count packed frames.
    pipe["up2x"] (a 2x depth head, head_2x.py): after the last window the H3 model is unloaded and a second pass turns
    the depth (first written to a temporary 1x file) into the final one at twice the processing size, each frame made
    from the 1x depth and the source frame read again at 2x. 12-22: running the 2x head between windows, next to H3
    in dynamic VRAM, aborted the process on long videos.
    Returns the depth video's description (for the export nodes; width / height = the written size)."""
    # an exact size asked for (the app node) or the video's own shape at long_side
    W, H = src.get("size") or processing_size(src["width"], src["height"], long_side)
    fps = Fraction(src["fps"])
    up2x = pipe.get("up2x")
    OW, OH = (2 * W, 2 * H) if up2x is not None else (W, H)              # the written depth's size
    k_win = max(1, (max(22, window_frames) - 5) // 17)
    j = min(max(0, (ctx_latents - 2) // 5), k_win - 1)                # ctx = 5j+2 latents (2, 7, 12 ...)
    ctx_n = 5 * j + 2
    blend = max(0, min(blend, ctx_n - 1))
    reader = PackedReader(video_io.FrameReader(src["path"], W, H, start=src["start"], duration=src["duration"],
                                               fps=fps if src.get("resample") else None), per_latent, W, H, sensitivity)
    path1 = out_path if up2x is None else os.path.splitext(out_path)[0] + "_1x.part.mkv"
    writer = video_io.VideoWriter(path1, W, H, fps, kind="ffv1_gray16")
    decoder = StreamDecoder(pipe["vae"], pipe.get("head"))
    pipe["timing"] = {}
    t_start = time.perf_counter()
    written, pos, eof = 0, 0, False    # pos: packed frames decoded so far
    buf: list[np.ndarray] = []         # packed frames from the current window's start
    ctx = pending = guide = None
    pending_tok = None
    k_prev = 0
    win = 0
    est = max(1, src.get("frames_est", 0))
    lat_win: list[int] = []            # per latent of the stream: the window that drew it
    debug = {"per_latent": [], "window": []}   # per written frame, for the compare save's debug overlay

    rng = [1.0, 0.0]                                                   # depth min / max, logged at the end
    last = {"depth": None, "pos": -1}                                  # the newest written frame, for the live preview
    buf_start = 0                                                      # packed index of buf[0]

    def put(frames):                                                    # [H, W] float depth -> the 16-bit master
        for g in frames:
            check_finite("depth head decode", g)
            rng[0], rng[1] = min(rng[0], g.min().item()), max(rng[1], g.max().item())
            writer.put((g.clamp(0, 1) * 65535.0 + 0.5).to(torch.int32).numpy().astype(np.uint16))

    def emit(parts):
        nonlocal written, pos
        for p in parts:
            g = p[0].mean(0).float()                                    # [n, H, W] grey (mean of R, G, B)
            for fr in g:
                if pos >= len(reader.keep):                             # the last window's padding
                    return
                if reader.keep[pos]:
                    put([fr])
                    written += 1
                    last["depth"], last["pos"] = fr, pos
                    q, r = divmod(pos, 17)
                    lat = 5 * q + (0 if r == 0 else 1 + (r - 1) // 4)
                    debug["per_latent"].append(reader.per_of[pos])
                    debug["window"].append(lat_win[min(lat, len(lat_win) - 1)] + 1)
                pos += 1

    head_c = pipe.get("head") if decoder.head_c else None

    def push(latents, w, tok=None):
        lat_win.extend([w] * latents.shape[2])
        side = None
        if head_c is not None:
            side = head_c.side_channels(tok, mm.get_torch_device())
        emit(decoder.push(apply_lcm(pipe.get("lcm"), latents, pipe.get("lcm_strength", 1.0)), side))

    def packed():                      # packed frames per source frame, so far
        real = sum(reader.keep)
        return len(reader.keep) / real if real else 1.0

    def parts():                       # how many windows it will be; with auto packing a guess from what was read so far
        return max(win + 1, 1 + math.ceil((est * packed() - 17 * k_win - 5) / (17 * (k_win - j))))

    def say(what):                     # for a progress that wants to know (the app's)
        if hasattr(progress, "phase"):
            progress.phase(what, win + 1, parts(), packed() if len(reader.keep) else None)

    if progress is not None:
        progress(0, est, {"window": 0, "elapsed_s": 0.0, "last_window_s": None})
    try:
        while True:
            t_win = time.perf_counter()
            held = 0 if win == 0 else 17 * j + 5                        # the context's frames, already in buf
            need = 17 * k_win + 5
            say("Reading frames")
            while len(buf) < need and not eof:
                f = reader.read()
                if f is None:
                    eof = True
                    break
                buf.append(f)
            new_avail = len(buf) - held
            if new_avail <= 0:
                if pending is not None:                                # the video ended right at a window's end
                    push(pending, win - 1, pending_tok)
                break
            if len(buf) >= need:
                k = k_win
            elif win == 0:
                k = max(1, math.ceil((len(buf) - 5) / 17))
            else:
                k = j + math.ceil(new_avail / 17)
            T = 17 * k + 5
            frames = np.stack(buf[:T] + [buf[-1]] * max(0, T - len(buf)))  # the last window: padded with its last frame
            x = torch.from_numpy(frames).float().div_(255.0)
            prefix = None if win == 0 or guide is None else guide[:, :, 5 * (k_prev - j):5 * k_prev]
            lat, guide = sample_window(pipe, x, ctx, seed, soft=blend if win > 0 else 0, guide_prefix=prefix, say=say)
            tok = pipe.pop("_tokens", None)                             # head C: [lt, H/32, W/32, 5376] or None
            k_prev = k
            del x, frames
            final = eof and len(buf) <= T
            a = 0 if win == 0 else ctx_n - blend                      # the soft rows held back last time come out now
            b = lat.shape[2] if final else lat.shape[2] - blend        # this window's last `blend` wait for the next
            new = lat[:, :, a:b]
            pending = None if final else lat[:, :, b:]
            pending_tok = None if final or tok is None else tok[b:]
            td = time.perf_counter()
            say("Decoding")
            push(new, win, None if tok is None else tok[a:b])
            pipe["timing"]["decode_s"] = pipe["timing"].get("decode_s", 0.0) + time.perf_counter() - td
            win += 1
            if progress is not None:
                i = last["pos"] - buf_start
                now = time.perf_counter()
                progress(min(written, est), max(est, written),
                         {"window": win, "elapsed_s": now - t_start, "last_window_s": now - t_win, "done": final,
                          "parts": win if final else parts(), "timing": dict(pipe["timing"]), "used": dict(reader.used),
                          "depth": last["depth"], "rgb": buf[i] if 0 <= i < len(buf) else None})
            if final:
                break
            # the next window starts 17(k - j) frames on; its first ctx_n latents are this window's last ones, as drawn
            ctx = lat[:, :, lat.shape[2] - ctx_n:].clone()
            buf = buf[17 * (k - j):]
            buf_start += 17 * (k - j)
        emit(decoder.finish())
        writer.close()
    except BaseException:
        writer.abort()
        reader.close()
        free_ram_copies(pipe["model"], pipe["vae"].patcher)
        raise
    reader.close()
    free_ram_copies(pipe["model"], pipe["vae"].patcher)
    n = written
    if up2x is not None:
        t2 = time.perf_counter()
        del decoder
        upscale_pass(up2x, path1, out_path, src, fps, W, H, n, progress, t_start)
        pipe["timing"]["up2x_s"] = time.perf_counter() - t2
    el = time.perf_counter() - t_start
    tm = {k: round(v, 1) for k, v in pipe["timing"].items()}
    packing = {"per_latent": {k: v for k, v in reader.used.items() if v}, "cost": round(len(reader.keep) / max(n, 1), 2)}
    LOG.info("[H3 depth] %d frames %dx%d%s in %d windows, %.1f s (%.2f fps); depth %.3f..%.3f; packing %s; %s", n, OW,
             OH, f" (2x of {W}x{H}, 2x head step {getattr(up2x, 'step', '?')})" if up2x is not None else "",
             win, el, n / max(el, 1e-6), rng[0], rng[1], packing, tm)
    return {"path": out_path, "width": OW, "height": OH, "processing": [W, H], "scale": 2 if up2x is not None else 1,
            "fps": str(fps), "frames": n, "source": src,
            "windows": win, "context_latents": ctx_n, "seconds": round(el, 1), "timing": tm, "packing": packing,
            "debug": debug}
