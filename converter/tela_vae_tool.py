#!/usr/bin/env python3
"""Encode reference image or decode Tela W4A8 latent .bin using official MiniMax-H3 Video VAE FP16."""
import argparse
import os
import struct
import subprocess
import sys
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def load_minimax_vae(vae_path: str, device: str = "mps"):
    sys.path.insert(0, "/tmp")
    comfy_mod = types.ModuleType("comfy")
    ops_mod = types.ModuleType("comfy.ops")
    qops_mod = types.ModuleType("comfy.quant_ops")
    rmsnorm_mod = types.ModuleType("comfy.rmsnorm")
    mm_mod = types.ModuleType("comfy.model_management")
    ldm_mod = types.ModuleType("comfy.ldm")
    ldm_m_mod = types.ModuleType("comfy.ldm.modules")
    ldm_attn_mod = types.ModuleType("comfy.ldm.modules.attention")

    class RMSNormShim(nn.Module):
        def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True, **kw):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(normalized_shape)) if elementwise_affine else None

        def forward(self, x):
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out = (x.float() * rms).to(x.dtype)
            if self.weight is not None:
                out = out * self.weight.to(x.dtype)
            return out

    class Conv3dShim(nn.Conv3d):
        def forward(self, x, autopad=None):
            if autopad == "causal_zero":
                kt = self.kernel_size[0]
                if kt > 1:
                    x = F.pad(x, (0, 0, 0, 0, kt - 1, 0))
            return super().forward(x)

    class OpsShim:
        Linear = nn.Linear
        Conv2d = nn.Conv2d
        Conv3d = Conv3dShim
        GroupNorm = nn.GroupNorm
        LayerNorm = nn.LayerNorm
        RMSNorm = RMSNormShim

        @staticmethod
        def cast_to_input(w, x):
            return w.to(device=x.device, dtype=x.dtype)

    ops_mod.disable_weight_init = OpsShim
    ops_mod.cast_to_input = OpsShim.cast_to_input

    def linear_input_act(linear, x, act, act_weight=None, residual=None, residual_scale=None, eps=1e-6, **kw):
        if act == "rms_norm":
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
            x = (x.float() * rms).to(x.dtype)
            if act_weight is not None:
                w = act_weight.weight if hasattr(act_weight, "weight") else act_weight
                x = x * w.to(device=x.device, dtype=x.dtype)
        elif act == "swiglu":
            a, b = x.chunk(2, dim=-1)
            x = F.silu(a) * b
        out = linear(x)
        if residual is not None:
            if residual_scale is not None:
                out = out * residual_scale.to(device=out.device, dtype=out.dtype) + residual
            else:
                out = out + residual
        return out

    def rms_rope_split_half(x, weight, cos, sin, eps=1e-6):
        # x: [B, H, N, D] or [B, N, H, D]; weight: [D]
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        x = (x.float() * rms).to(x.dtype)
        if weight is not None:
            x = x * weight.to(device=x.device, dtype=x.dtype)
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        c = cos.to(device=x.device, dtype=x.dtype)
        s = sin.to(device=x.device, dtype=x.dtype)
        while c.ndim < x.ndim:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        if c.shape[-1] == x.shape[-1]:
            c = c[..., :half]
            s = s[..., :half]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    def ck_rms_rope(q, k, rope, qk_scale, epsilon=1e-6, rot_dim=None):
        # q, k: [B, L, H, D]; rope: [..., rot_dim//2, 2] (cos, sin) or (cos, sin)
        def apply_one(x, w):
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + epsilon)
            x = (x.float() * rms).to(x.dtype)
            if w is not None:
                x = x * w.to(device=x.device, dtype=x.dtype)
            if isinstance(rope, (tuple, list)):
                c, s = rope[0], rope[1]
            elif rope.shape[-2:] == (2, 2):
                # ComfyUI 2x2 rotation matrix format: [..., half, 2, 2]
                c, s = rope[..., 0, 0], rope[..., 1, 0]
            else:
                c, s = rope[..., 0], rope[..., 1]
            c = c.to(device=x.device, dtype=x.dtype)
            s = s.to(device=x.device, dtype=x.dtype)
            # Align shape to [B, L, 1, half] (x is [B, L, H, D])
            if c.ndim == 2:
                c = c.unsqueeze(0).unsqueeze(2)
                s = s.unsqueeze(0).unsqueeze(2)
            elif c.ndim == 3:
                c = c.unsqueeze(2)
                s = s.unsqueeze(2)
            elif c.ndim == 4 and c.shape[1] == 1 and c.shape[2] == x.shape[1]:
                c = c.transpose(1, 2)
                s = s.transpose(1, 2)
            rd = rot_dim if rot_dim is not None else c.shape[-1] * 2
            half = rd // 2
            x_rot, x_pass = x[..., :rd], x[..., rd:]
            x1, x2 = x_rot[..., :half], x_rot[..., half:]
            out_rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
            return torch.cat([out_rot, x_pass], dim=-1) if x_pass.shape[-1] > 0 else out_rot

        wq = qk_scale[0] if qk_scale.ndim == 2 else qk_scale
        wk = qk_scale[1] if qk_scale.ndim == 2 else qk_scale
        return apply_one(q, wq), apply_one(k, wk)

    ck_mod = types.SimpleNamespace(rms_rope_split_half=ck_rms_rope, rms_rope_split_half_=ck_rms_rope)
    qops_mod.ck = ck_mod
    ops_mod.QuantizedTensor = type("QuantizedTensor", (), {})
    ops_mod.linear_input_act = linear_input_act
    ops_mod.rms_rope_split_half = rms_rope_split_half
    rmsnorm_mod.RMSNorm = RMSNormShim
    mm_mod.intermediate_device = lambda: torch.device("cpu")
    mm_mod.get_free_memory = lambda dev=None: 16 * 1024**3

    def opt_attn(q, k, v, heads, mask=None, skip_reshape=False, **kw):
        if not skip_reshape:
            b, n, c = q.shape
            d = c // heads
            q = q.view(b, n, heads, d).transpose(1, 2)
            k = k.view(b, k.shape[1], heads, d).transpose(1, 2)
            v = v.view(b, v.shape[1], heads, d).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)

    ldm_attn_mod.optimized_attention = opt_attn
    ldm_attn_mod.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = False

    comfy_mod.ops = ops_mod
    comfy_mod.quant_ops = qops_mod
    comfy_mod.rmsnorm = rmsnorm_mod
    comfy_mod.model_management = mm_mod
    comfy_mod.ldm = ldm_mod
    ldm_mod.modules = ldm_m_mod
    ldm_m_mod.attention = ldm_attn_mod

    sys.modules["comfy"] = comfy_mod
    sys.modules["comfy.ops"] = ops_mod
    sys.modules["comfy.quant_ops"] = qops_mod
    sys.modules["comfy.rmsnorm"] = rmsnorm_mod
    sys.modules["comfy.model_management"] = mm_mod
    sys.modules["comfy.ldm"] = ldm_mod
    sys.modules["comfy.ldm.modules"] = ldm_m_mod
    sys.modules["comfy.ldm.modules.attention"] = ldm_attn_mod

    import minimax_vae as mv
    sd = load_file(vae_path)
    vae = mv.MiniMaxH3VideoVAE()
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    print(f"Loaded official MiniMax-H3 VideoVAE: missing={len(missing)}, unexpected={len(unexpected)}")
    dev = torch.device(device if (device == "cpu" or torch.backends.mps.is_available()) else "cpu")
    vae = vae.to(device=dev, dtype=torch.float16).eval()
    return vae, mv, dev


def cmd_encode(args):
    vae, mv, dev = load_minimax_vae(args.vae, args.device)
    img = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=dev, dtype=torch.float16)
    with torch.no_grad():
        # vae.encode() already returns normalized latents: (mean - latents_mean) / latents_std
        z_norm = vae.encode(x)  # [1, 24, 1, H/16, W/16]
        if isinstance(z_norm, (tuple, list)):
            z_norm = z_norm[0]
        z_norm = z_norm.float().cpu()
    _, c, t, h_lat, w_lat = z_norm.shape
    h_tok, w_tok = h_lat // 2, w_lat // 2
    # Exact Tela dit_embed.cu patchify order: [h_tok, w_tok, c=24, dy=2, dx=2] -> [h_tok, w_tok, 96]
    z_patch = z_norm[0, :, 0].view(c, h_tok, 2, w_tok, 2).permute(1, 3, 0, 2, 4).contiguous().view(h_tok, w_tok, 96)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(struct.pack("<iii", h_tok, w_tok, 96))
        f.write(z_patch.numpy().astype(np.float32).tobytes())
    print(f"Saved cond latent: {args.out} ({h_tok}x{w_tok}x96), mean={z_patch.mean():.4f}, std={z_patch.std():.4f}")


def cmd_decode(args):
    vae, mv, dev = load_minimax_vae(args.vae, args.device)
    with open(args.latent, "rb") as f:
        t_lat, h_tok, w_tok, ch = struct.unpack("<iiii", f.read(16))
        raw = np.frombuffer(f.read(), dtype=np.float32)
    assert ch == 96, f"Expected 96 channels, got {ch}"
    z_patch = torch.from_numpy(raw.copy()).view(t_lat, h_tok, w_tok, 24, 2, 2)
    # Unpatchify to [1, 24, t_lat, h_tok*2, w_tok*2]
    z_norm = z_patch.permute(3, 0, 1, 4, 2, 5).contiguous().view(1, 24, t_lat, h_tok * 2, w_tok * 2)
    print(f"Loaded latent: {z_norm.shape}, min={z_norm.min():.3f}, max={z_norm.max():.3f}, std={z_norm.std():.3f}")
    # vae.decode() already denormalizes (z * latents_std + latents_mean) and returns pixels in [0, 1]!
    z = z_norm.to(device=dev, dtype=torch.float16)
    with torch.no_grad():
        vid = vae.decode(z)  # [1, 3, F, H, W] in [0, 1]
    vid = (vid[0].float().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    vid = vid.permute(1, 2, 3, 0).numpy()  # [F, H, W, 3]
    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(vid.shape[0]):
        Image.fromarray(vid[i]).save(os.path.join(args.out_dir, f"frame_{i:04d}.png"))
    print(f"Saved {vid.shape[0]} frames ({vid.shape[2]}x{vid.shape[1]}) to {args.out_dir}")
    if args.mp4:
        os.makedirs(os.path.dirname(os.path.abspath(args.mp4)), exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-framerate", str(args.fps),
            "-i", os.path.join(args.out_dir, "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.mp4
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Encoded MP4: {args.mp4}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("encode")
    pe.add_argument("--vae", default="/Users/scsonic/Documents/Android-Pi-H3/work_models/minimax_h3_video_vae_fp16.safetensors")
    pe.add_argument("--image", required=True)
    pe.add_argument("--width", type=int, default=384)
    pe.add_argument("--height", type=int, default=512)
    pe.add_argument("--out", required=True)
    pe.add_argument("--device", default="mps")

    pd = sub.add_parser("decode")
    pd.add_argument("--vae", default="/Users/scsonic/Documents/Android-Pi-H3/work_models/minimax_h3_video_vae_fp16.safetensors")
    pd.add_argument("--latent", required=True)
    pd.add_argument("--out-dir", required=True)
    pd.add_argument("--mp4", default="")
    pd.add_argument("--fps", type=int, default=24)
    pd.add_argument("--device", default="mps")

    args = p.parse_args()
    if args.cmd == "encode":
        cmd_encode(args)
    else:
        cmd_decode(args)
