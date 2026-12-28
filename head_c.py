"""Token head C (scripts/head_c.py in the project): the D8 decode route fine-tuned on the depth LoRA's own outputs, plus a
side path that feeds the DiT's final hidden states (5376 numbers per 2x2 latent cell, before the 96-number output
layer) into the VAE decoder. One pass, part of the decoder; no post-processing.

    sampling   a hook on the DiT's final_layer.video_out keeps its input (the target rows) for each window
    decoding   tokens -> side_in (Linear 5376 -> 4 x S) -> S channels per latent cell, carried next to the latent through
               the VAE's own tiles and chunks; inside the decoder, after block K they are added (side_out, made zero-mean
               per decoder call, as trained) to the residual stream; blocks K.. and proj_out carry the trained LoRA;
               the fine-tuned conv depth head (depth_head.py) reads the final tokens as before

File (models/depth_heads, metadata kind=head_c): head.*, side_in.*, side_out.*, lora.<block>.<module>.down/up.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .depth_head import DepthHead, depth_to_pixels, run_head, stock_to_depth
from .fast_head import FastHead

NUM_BLOCKS = 36


class HeadC(nn.Module):
    kind = "head_c"

    def __init__(self, meta: dict, sd: dict) -> None:
        super().__init__()
        self.S, self.K = int(meta["side"]), NUM_BLOCKS - int(meta["blocks"])
        widths = tuple(int(w) for w in meta.get("widths", "128,64,48,32").split(","))
        self.head = DepthHead(int(meta.get("dim", 2048)), int(meta.get("c0", 384)), int(meta.get("c1", 192)), widths,
                              int(meta.get("patch_t", 4)))
        self.head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")})
        self.side_in = nn.Linear(5376, 4 * self.S)
        self.side_out = nn.Linear(self.S, 2048)
        self.side_in.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("side_in.")})
        self.side_out.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("side_out.")})
        self.lora = {k[5:]: v for k, v in sd.items() if k.startswith("lora.")}  # "32.attn.to_qkv.down" -> tensor
        self.fast = False    # the faster form of the conv head (fast_head.py)
        self._fast = None
        self._blocks = None  # (device, dtype, [merged blocks K..35], merged proj_out)

    # ---------------------------------------------------------------- tokens -> side channels
    @torch.inference_mode()
    def side_channels(self, tok: torch.Tensor, device) -> torch.Tensor:
        """tok [t, th, tw, 5376] -> [1, S, t, 2th, 2tw] float32 on `device` (cell order as in training)."""
        t, th, tw, _ = tok.shape
        lin = self.side_in.to(device)
        s = lin(tok.to(device, torch.float32))
        s = s.view(1, t, th, tw, 2, 2, self.S).permute(0, 6, 1, 2, 4, 3, 5)
        return s.reshape(1, self.S, t, 2 * th, 2 * tw)

    # ---------------------------------------------------------------- the decoder's last blocks, LoRA merged
    def _merged(self, dec, device, dtype):
        """Fresh copies of decoder blocks K.. and proj_out with the LoRA merged in (built from ComfyUI's own classes:
        its live modules carry the memory manager's native buffers and cannot be deep-copied)."""
        if self._blocks is not None and self._blocks[0] == (device, dtype):
            return self._blocks[1], self._blocks[2]
        import comfy.ldm.minimax.vae as h3vae
        import comfy.ops
        ops = comfy.ops.disable_weight_init

        def merged_sd(mod: nn.Module, keys: dict[str, str]) -> dict:
            sd = {k: v.detach().to("cpu", torch.float32).clone() for k, v in mod.state_dict().items()}
            for wkey, lkey in keys.items():
                sd[wkey] += self.lora[f"{lkey}.up"].float() @ self.lora[f"{lkey}.down"].float()
            return sd

        blocks = []
        a0 = dec.transformer_blocks[0].attn
        for i in range(self.K, NUM_BLOCKS):
            src = dec.transformer_blocks[i]
            b = h3vae.TransformerBlock(heads=a0.heads, dim_head=a0.dim_head, bias=src.attn.to_qkv.bias is not None,
                                       eps=src.norm1.eps, operations=ops)
            names = ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
            b.load_state_dict(merged_sd(src, {f"{n}.weight": f"{i}.{n}" for n in names}), strict=False)
            blocks.append(b.to(device, dtype).eval())
        po = dec.proj_out
        proj = ops.Linear(po.in_features, po.out_features, bias=po.bias is not None)
        proj.load_state_dict(merged_sd(po, {"weight": "proj_out.self"}))
        proj = proj.to(device, dtype).eval()
        self._blocks = ((device, dtype), blocks, proj)
        return blocks, proj

    def decoder_forward(self):
        """A replacement for comfy.ldm.minimax.vae.ViT3DDecoder.forward on [B, 24 + S, T, H, W] input."""
        import comfy.ldm.minimax.vae as h3vae
        import comfy.ops
        hc = self

        def forward(self_, x):
            B, C, T, H, W = x.shape
            lat, side = x[:, :24], x[:, 24:]
            h = self_.x_embedder(lat.flatten(2).transpose(1, 2))
            n = h.shape[1]
            h = torch.cat([h, comfy.ops.cast_to_input(self_.register_tokens, h).expand(B, -1, -1),
                           torch.zeros_like(h[:, 0:1, :])], dim=1)
            ids = self_._token_ids(T, H, W, x.device, x.dtype).expand(B, -1, -1)
            ids = torch.cat([ids, torch.zeros((B, 1 + self_.num_register_tokens, 3), device=x.device, dtype=ids.dtype)],
                            dim=1)
            rope = self_.pos_embed(ids)
            for block in self_.transformer_blocks[: hc.K]:
                h = block(h, rope)
            s = hc.side_out.to(x.device)(side.flatten(2).transpose(1, 2).float())
            s = s - s.mean(dim=1, keepdim=True)  # zero-mean per decoder call: local detail only (as trained)
            h = torch.cat([h[:, :n] + s.to(h.dtype), h[:, n:]], dim=1)
            blocks, proj = hc._merged(self_, h.device, h.dtype)
            for block in blocks:
                h = block(h, rope)
            tokens = self_.norm_out(h)[:, :n]
            stock = h3vae.unpatchify(proj(tokens), B, T, H, W, self_.out_channels, self_.patch_size_t, self_.patch_size)
            if hc.fast and x.device.type == "cuda":
                if hc._fast is None or hc._fast.key[0] != x.device:
                    hc._fast = FastHead(hc.head, x.device)
                return depth_to_pixels(torch.cat([hc._fast(tk, T, H, W, stock_to_depth(sp.float()))
                                                  for tk, sp in zip(tokens.split(1), stock.split(1))]))
            return run_head(hc.head.to(x.device), tokens, stock, T, H, W, dtype=torch.bfloat16)

        return forward


def load_head_c(meta: dict, sd: dict) -> HeadC:
    return HeadC(meta, sd).eval().requires_grad_(False)


class TokenCapture:
    """Keeps the input of the DiT's final_layer.video_out (the modulated final hidden states of the video rows) from
    the last model call while active."""

    def __init__(self, model_patcher) -> None:
        self.mod = model_patcher.model.diffusion_model.final_layer.video_out
        self.rows = None
        self.calls = 0
        self.handle = None

    def __enter__(self):
        def keep(_m, inputs):
            r = inputs[0]
            self.rows = (r[0] if r.ndim == 3 else r).detach().to("cpu", torch.float16)
            self.calls += 1
        self.handle = self.mod.register_forward_pre_hook(keep)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def tokens(self, lt: int, th: int, tw: int) -> torch.Tensor:
        """The target video's rows (the first lt * th * tw: guide rows follow them) -> [lt, th, tw, 5376]."""
        if self.rows is None:
            raise RuntimeError("H3 head C: the model's final layer was never called (is this the MiniMax H3 DiT?)")
        n = lt * th * tw
        if self.rows.shape[0] < n:
            raise RuntimeError(f"H3 head C: captured {self.rows.shape[0]} video rows, need {n}")
        return self.rows[:n].reshape(lt, th, tw, -1)
