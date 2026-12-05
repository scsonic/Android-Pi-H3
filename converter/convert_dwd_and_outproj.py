#!/usr/bin/env python3
"""
Convert pi_h3_1_5_2step_dwd_adapter.safetensors + GGUF adaln_t_table ->
  1. attn_tile.mnn          (5 KB weightless OpenCL Q-chunked FlashAttention kernel for 50 DiT layers)
  2. dit_out_proj_int4.mnn  (norm_out with AdaLN + proj_out [96, 5376] + audio_proj_out [32, 5376])
  3. dwd_refiner_int4.mnn   (100% aligned SolH3DWDHead: dwd_norm_out + 32 heads x 64 dim + interleaved QKV
                             + QK RMSNorm + 4 register_tokens + first_frame_proj_out/proj_out + ImageNet RGB)
"""
import argparse
import math
import subprocess
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SOL_NUM_HEADS = 32
SOL_HEAD_DIM = 64
SOL_DIM = SOL_NUM_HEADS * SOL_HEAD_DIM  # 2048
SOL_ROPE_THETA = 100.0
SOL_ROPE_DIM = 48  # int(64 * 0.75) -> 24 cos/sin pairs (8 freqs x 3 axes)
SOL_WINDOW = 16
SOL_BLOCK = 5
SOL_T_SHIFT = 2
SOL_TIME_NORM = 5.0


def build_sol_rope_and_mask(H: torch.Tensor, W: torch.Tensor, s: int, st: int, inv_freq: torch.Tensor):
    """Exact Sol-H3 3D rotary pos embed + 16x16 shifted-window attention mask for T=1, spatial (H, W).
    Returns:
      cos, sin: [1, 1, H*W, 24]
      attn_mask: [1, 1, H*W+5, H*W+5] float32 (0.0 allowed, -1e4 masked)
    """
    lt = torch.tensor([(0 + st) % SOL_BLOCK], dtype=torch.float32)
    ys = torch.arange(H, dtype=torch.float32) + float(s)
    xs = torch.arange(W, dtype=torch.float32) + float(s)
    ly = torch.remainder(ys, float(SOL_WINDOW))
    lx = torch.remainder(xs, float(SOL_WINDOW))
    t = (lt + 0.5) / SOL_TIME_NORM * 2.0 - 1.0      # [1]
    hy = (ly + 0.5) / float(SOL_WINDOW) * 2.0 - 1.0  # [H]
    wx = (lx + 0.5) / float(SOL_WINDOW) * 2.0 - 1.0  # [W]
    t_grid = t.view(1, 1, 1).expand(1, H, W)
    y_grid = hy.view(1, H, 1).expand(1, H, W)
    x_grid = wx.view(1, 1, W).expand(1, H, W)
    grid = torch.stack([t_grid, y_grid, x_grid], dim=-1).reshape(1, -1, 3)  # [1, H*W, 3]
    angles = (2.0 * math.pi) * grid.unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)  # [1, H*W, 3, 8]
    angles = angles.reshape(1, 1, -1, SOL_ROPE_DIM // 2)  # [1, 1, H*W, 24]

    # Exact 16x16 shifted-window ID per spatial token: win_id = floor((y+s)/16) * 256 + floor((x+s)/16)
    wy = torch.floor(ys / float(SOL_WINDOW)).view(H, 1).expand(H, W)
    wx_id = torch.floor(xs / float(SOL_WINDOW)).view(1, W).expand(H, W)
    win_id = (wy * 256.0 + wx_id).reshape(-1)  # [H*W]
    same_win = (win_id.unsqueeze(1) == win_id.unsqueeze(0))  # [N, N]
    # Global tokens (last 5) attend to all tokens and are attended to by all tokens
    N = H * W
    allow = torch.ones((N + 5, N + 5), dtype=torch.bool)
    allow[:N, :N] = same_win
    attn_mask = torch.where(allow, torch.zeros((N + 5, N + 5), dtype=torch.float32),
                            torch.full((N + 5, N + 5), -1e4, dtype=torch.float32))
    return torch.cos(angles), torch.sin(angles), attn_mask.unsqueeze(0).unsqueeze(0)


def apply_sol_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate first 48 dims of spatial tokens (all except last 5 global tokens) in [B, 32, L, 64]."""
    spatial = x[:, :, :-5, :]
    glob = x[:, :, -5:, :]
    half = SOL_ROPE_DIM // 2  # 24
    first = spatial[:, :, :, :half]
    second = spatial[:, :, :, half:SOL_ROPE_DIM]
    rest = spatial[:, :, :, SOL_ROPE_DIM:]
    rot_first = first * cos - second * sin
    rot_second = second * cos + first * sin
    spatial_rot = torch.cat([rot_first, rot_second, rest], dim=-1)
    return torch.cat([spatial_rot, glob], dim=2)


class AttnTileOp(nn.Module):
    """Weightless Q-tiled Attention executed on Adreno OpenCL without allocating [56, N, N]."""
    def forward(self, q_chunk: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q_chunk: [1, 56, Bq, 128], k: [1, 56, N, 128], v: [1, 56, N, 128]
        scale = 1.0 / math.sqrt(128.0)
        scores = torch.matmul(q_chunk, k.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v)


class TokenRefinerBlock(nn.Module):
    """Exact MiniMaxH3TokenRefinerBlock (no RoPE, no AdaLN, RMSNorm + QK-RMSNorm + SwiGLU)."""
    def __init__(self, hidden_size: int = 5376, num_heads: int = 56, head_dim: int = 128, ffn_dim: int = 14336):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.norm1 = nn.Parameter(torch.ones(hidden_size))
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.qkv_proj = nn.Linear(hidden_size, 3 * num_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.norm2 = nn.Parameter(torch.ones(hidden_size))
        self.fc1 = nn.Linear(hidden_size, 2 * ffn_dim, bias=False)
        self.fc2 = nn.Linear(ffn_dim, hidden_size, bias=False)

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.rms_norm(x, self.norm1)
        qkv = self.qkv_proj(h)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.rms_norm(q.view(B, L, self.num_heads, self.head_dim), self.q_norm).transpose(1, 2)
        k = self.rms_norm(k.view(B, L, self.num_heads, self.head_dim), self.k_norm).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
        x = x + self.out_proj(attn)

        h2 = self.rms_norm(x, self.norm2)
        g, u = self.fc1(h2).chunk(2, dim=-1)
        x = x + self.fc2(F.silu(g) * u)
        return x


class MiniMaxH3TokenRefinerMNN(nn.Module):
    def __init__(self, hidden_size: int = 5376):
        super().__init__()
        self.blocks = nn.ModuleList([TokenRefinerBlock(hidden_size) for _ in range(2)])
        self.final_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, text_embeds: torch.Tensor) -> torch.Tensor:
        x = text_embeds
        for blk in self.blocks:
            x = blk(x)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.final_norm


class SolH3BlockAligned(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.Parameter(torch.ones(SOL_DIM))
        self.norm2 = nn.Parameter(torch.ones(SOL_DIM))
        self.scale1 = nn.Parameter(torch.ones(SOL_DIM))
        self.scale2 = nn.Parameter(torch.ones(SOL_DIM))
        self.to_qkv = nn.Linear(SOL_DIM, 3 * SOL_DIM, bias=True)
        self.to_out = nn.Linear(SOL_DIM, SOL_DIM, bias=True)
        self.w1 = nn.Linear(SOL_DIM, 2 * SOL_DIM * 4, bias=True)
        self.w2 = nn.Linear(SOL_DIM * 4, SOL_DIM, bias=True)

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor = None, eps: float = 1e-5) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return y if w is None else y * w

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: [1, L, 2048] (includes 5 global tokens appended at the end)
        B, L, D = x.shape
        h = self.rms_norm(x, self.norm1)
        # Official SolH3Block: qkv = to_qkv(h).view(B, L, heads, 3, head_dim)
        qkv = self.to_qkv(h).view(B, L, SOL_NUM_HEADS, 3, SOL_HEAD_DIM)
        q = self.rms_norm(qkv[:, :, :, 0, :]).transpose(1, 2)  # [B, 32, L, 64]
        k = self.rms_norm(qkv[:, :, :, 1, :]).transpose(1, 2)
        v = qkv[:, :, :, 2, :].transpose(1, 2)
        q = apply_sol_rope(q, cos, sin)
        k = apply_sol_rope(k, cos, sin)
        scale = 1.0 / math.sqrt(float(SOL_HEAD_DIM))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + attn_mask
        probs = F.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v)
        attn = attn.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.to_out(attn) * self.scale1

        h2 = self.rms_norm(x, self.norm2)
        g, u = self.w1(h2).chunk(2, dim=-1)
        x = x + self.w2(F.silu(g) * u) * self.scale2
        return x


class SolH3DwdRefinerAligned(nn.Module):
    def __init__(self, dwd_scale: np.ndarray, dwd_shift: np.ndarray):
        super().__init__()
        self.register_buffer("dwd_scale", torch.from_numpy(dwd_scale.astype(np.float32)))
        self.register_buffer("dwd_shift", torch.from_numpy(dwd_shift.astype(np.float32)))
        inv_freq = 1.0 / (SOL_ROPE_THETA ** torch.arange(0, 1, 6.0 / SOL_ROPE_DIM, dtype=torch.float32))
        self.register_buffer("inv_freq", inv_freq)
        self.feature_expand = nn.Linear(5376, 8192, bias=True)
        self.register_tokens = nn.Parameter(torch.zeros(1, 4, SOL_DIM))
        self.blocks = nn.ModuleList([SolH3BlockAligned() for _ in range(8)])
        self.norm_out = nn.LayerNorm(SOL_DIM, eps=1e-5)
        self.proj_out = nn.Linear(SOL_DIM, 3 * 4 * 16 * 16, bias=True)  # 3072
        self.register_buffer("rgb_mean", torch.tensor([-0.03, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))

    def forward(self, video_features: torch.Tensor) -> torch.Tensor:
        # video_features: [1, 1, Ht, Wt, 5376]
        B, T, Ht, Wt, _ = video_features.shape
        # 1. Apply MiniMaxH3DWDAdaLayerNormOut (AdaLayerNormContinuous: LayerNorm without affine + scale/shift)
        h = F.layer_norm(video_features, (5376,), eps=1e-5)
        h = h * (1.0 + self.dwd_scale) + self.dwd_shift

        # 2. Expand to 2x2 Sol tokens of dim 2048 in (Ht*2, Wt*2) spatial grid
        x = self.feature_expand(h)  # [1, 1, Ht, Wt, 8192]
        x = x.view(B, T, Ht, Wt, 2, 2, SOL_DIM).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, Ht * 2 * Wt * 2, SOL_DIM)

        # 2b. Precompute Sol 3D RoPE + 16x16 shifted-window masks for even (s=0, st=0) and odd (s=8, st=2) layers
        cos_even, sin_even, mask_even = build_sol_rope_and_mask(Ht * 2, Wt * 2, 0, 0, self.inv_freq)
        cos_odd, sin_odd, mask_odd = build_sol_rope_and_mask(Ht * 2, Wt * 2, SOL_WINDOW // 2, SOL_T_SHIFT, self.inv_freq)

        # 3. Append 5 global tokens (4 pretrained register_tokens + 1 zero class token)
        g = torch.cat([self.register_tokens, torch.zeros(1, 1, SOL_DIM, dtype=x.dtype, device=x.device)], dim=1)
        xg = torch.cat([x, g], dim=1)
        for idx, blk in enumerate(self.blocks):
            if idx % 2 == 0:
                xg = blk(xg, cos_even, sin_even, mask_even)
            else:
                xg = blk(xg, cos_odd, sin_odd, mask_odd)
        x = xg[:, :-5, :]
        x = self.norm_out(x)

        # 4. Project to 4 frames of 3x16x16 per Sol token -> [4, 3, Ht*32, Wt*32]
        pix = self.proj_out(x)  # [1, (Ht*2)*(Wt*2), 3072]
        pix = pix.view(Ht * 2, Wt * 2, 3, 4, 16, 16).permute(3, 2, 0, 4, 1, 5).contiguous()
        pix = pix.view(4, 3, Ht * 32, Wt * 32)

        # 5. Official LakonLab RGBColorEncoder decode -> [-1, 1] directly (fixes green tint!)
        return (pix * self.rgb_std + self.rgb_mean).clamp(-1.0, 1.0)


class DitOutProjAligned(nn.Module):
    def __init__(self, out_scale: np.ndarray, out_shift: np.ndarray):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(5376))
        self.register_buffer("out_scale", torch.from_numpy(out_scale.astype(np.float32)))
        self.register_buffer("out_shift", torch.from_numpy(out_shift.astype(np.float32)))
        self.proj_out = nn.Linear(5376, 96, bias=True)
        self.audio_proj_out = nn.Linear(5376, 32, bias=True)

    def forward(self, hidden_states: torch.Tensor):
        h = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.norm_w
        h = h * (1.0 + self.out_scale) + self.out_shift
        return self.proj_out(h), self.audio_proj_out(h)


def lerp_temb(t_table: np.ndarray, t_val: float) -> np.ndarray:
    steps = t_table.shape[0] - 1
    pos = np.clip(t_val, 0.0, 1.0) * steps
    lo = min(int(math.floor(pos)), steps - 1)
    frac = pos - lo
    return t_table[lo] * (1.0 - frac) + t_table[lo + 1] * frac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quant-bits", type=int, default=8, choices=[4, 8])
    parser.add_argument("--mnn-convert", type=str, default="/Users/scsonic/miniconda3/bin/MNNConvert")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export weightless OpenCL Q-tiled Attention op (attn_tile.mnn)
    tile_onnx = args.output_dir / "_tmp_attn_tile.onnx"
    tile_mnn = args.output_dir / "attn_tile.mnn"
    torch.onnx.export(
        AttnTileOp().eval(),
        (torch.randn(1, 56, 64, 128), torch.randn(1, 56, 128, 128), torch.randn(1, 56, 128, 128)),
        str(tile_onnx),
        input_names=["q_chunk", "k", "v"],
        output_names=["attn_out"],
        dynamic_axes={
            "q_chunk": {2: "q_len"},
            "k": {2: "kv_len"},
            "v": {2: "kv_len"},
            "attn_out": {2: "q_len"},
        },
        opset_version=17,
        dynamo=False,
    )
    subprocess.run([args.mnn_convert, "-f", "ONNX", "--modelFile", str(tile_onnx), "--MNNModel", str(tile_mnn), "--bizCode", "pih3"], check=True)
    tile_onnx.unlink(missing_ok=True)
    print(f"[OK] {tile_mnn.name} ({tile_mnn.stat().st_size / 1e3:.1f} KB)")

    # Read adaln_t_table from GGUF for final step t_video = 1 - 6/7 = 1/7
    reader = gguf.GGUFReader(str(args.gguf), mode="r")
    tmap = {t.name: t for t in reader.tensors}
    t_table = gguf.quants.dequantize(tmap["adaln_t_table"].data, tmap["adaln_t_table"].tensor_type).astype(np.float32)
    if t_table.shape[0] == 8:
        t_table = t_table.T  # (1025, 8)
    temb_step0 = lerp_temb(t_table, 0.0)
    temb_step1 = lerp_temb(t_table, 1.0 / 7.0)  # final step video t_transformer = 1 - 6/7
    silu_temb1 = temb_step1 / (1.0 + np.exp(-temb_step1))

    with safe_open(str(args.adapter), framework="numpy") as f:
        def t(k):
            return f.get_tensor(k).astype(np.float32)

        # MiniMaxH3DWDAdaLayerNormOut: scale, shift = linear(silu(temb)).chunk(2)
        dwd_w = t("dwd_norm_out.linear.weight")  # (10752, 8)
        dwd_b = t("dwd_norm_out.linear.bias")    # (10752,)
        dwd_mod = (dwd_w @ silu_temb1) + dwd_b
        dwd_scale, dwd_shift = dwd_mod[:5376], dwd_mod[5376:]

        # MiniMaxH3PrunedAdaLayerNormOut: shift, scale = linear(temb).chunk(2)
        out_w = t("norm_out.linear.weight")  # (10752, 8)
        out_b = t("norm_out.linear.bias")    # (10752,)
        out_mod = (out_w @ temb_step0) + out_b
        out_shift, out_scale = out_mod[:5376], out_mod[5376:]

        dwd = SolH3DwdRefinerAligned(dwd_scale, dwd_shift).eval()
        out_proj = DitOutProjAligned(out_scale, out_shift).eval()
        with torch.no_grad():
            dwd.feature_expand.weight.copy_(torch.from_numpy(t("dwd_pixel_refiner.feature_expand.weight")))
            dwd.feature_expand.bias.copy_(torch.from_numpy(t("dwd_pixel_refiner.feature_expand.bias")))
            dwd.register_tokens.copy_(torch.from_numpy(t("dwd_pixel_refiner.register_tokens")))
            for i, blk in enumerate(dwd.blocks):
                p = f"dwd_pixel_refiner.blocks.{i}"
                blk.norm1.copy_(torch.from_numpy(t(f"{p}.norm1.weight")))
                blk.norm2.copy_(torch.from_numpy(t(f"{p}.norm2.weight")))
                blk.scale1.copy_(torch.from_numpy(t(f"{p}.scale1")))
                blk.scale2.copy_(torch.from_numpy(t(f"{p}.scale2")))
                blk.to_qkv.weight.copy_(torch.from_numpy(t(f"{p}.attn.to_qkv.weight")))
                blk.to_qkv.bias.copy_(torch.from_numpy(t(f"{p}.attn.to_qkv.bias")))
                blk.to_out.weight.copy_(torch.from_numpy(t(f"{p}.attn.to_out.weight")))
                blk.to_out.bias.copy_(torch.from_numpy(t(f"{p}.attn.to_out.bias")))
                blk.w1.weight.copy_(torch.from_numpy(t(f"{p}.ff.w1.weight")))
                blk.w1.bias.copy_(torch.from_numpy(t(f"{p}.ff.w1.bias")))
                blk.w2.weight.copy_(torch.from_numpy(t(f"{p}.ff.w2.weight")))
                blk.w2.bias.copy_(torch.from_numpy(t(f"{p}.ff.w2.bias")))
            dwd.norm_out.weight.copy_(torch.from_numpy(t("dwd_pixel_refiner.norm_out.weight")))
            dwd.norm_out.bias.copy_(torch.from_numpy(t("dwd_pixel_refiner.norm_out.bias")))
            dwd.proj_out.weight.copy_(torch.from_numpy(t("dwd_pixel_refiner.proj_out.weight")))
            dwd.proj_out.bias.copy_(torch.from_numpy(t("dwd_pixel_refiner.proj_out.bias")))

            out_proj.norm_w.copy_(torch.from_numpy(t("norm_out.norm.weight")))
            out_proj.proj_out.weight.copy_(torch.from_numpy(t("proj_out.weight")))
            out_proj.proj_out.bias.copy_(torch.from_numpy(t("proj_out.bias")))
            out_proj.audio_proj_out.weight.copy_(torch.from_numpy(t("audio_proj_out.weight")))
            out_proj.audio_proj_out.bias.copy_(torch.from_numpy(t("audio_proj_out.bias")))

    tag = f"int{args.quant_bits}"
    # 2. Export dit_out_proj_{tag}.mnn
    out_onnx = args.output_dir / "_tmp_dit_out_proj.onnx"
    out_mnn = args.output_dir / f"dit_out_proj_{tag}.mnn"
    torch.onnx.export(
        out_proj, (torch.randn(1, 32, 5376),), str(out_onnx),
        input_names=["hidden_states"], output_names=["video_vel", "audio_vel"],
        dynamic_axes={"hidden_states": {1: "seq_len"}, "video_vel": {1: "seq_len"}, "audio_vel": {1: "seq_len"}},
        opset_version=17, dynamo=False,
    )
    subprocess.run([args.mnn_convert, "-f", "ONNX", "--modelFile", str(out_onnx), "--MNNModel", str(out_mnn),
                    "--bizCode", "pih3", "--weightQuantBits", "8", "--weightQuantAsymmetric"], check=True)
    out_onnx.unlink(missing_ok=True)
    print(f"[OK] {out_mnn.name} ({out_mnn.stat().st_size / 1e6:.2f} MB)")

    # 3. Export aligned dwd_refiner_{tag}.mnn
    dwd_onnx = args.output_dir / "_tmp_dwd_refiner.onnx"
    dwd_mnn = args.output_dir / f"dwd_refiner_{tag}.mnn"
    torch.onnx.export(
        dwd, (torch.randn(1, 1, 4, 4, 5376),), str(dwd_onnx),
        input_names=["video_features"], output_names=["rgb_frames"],
        dynamic_axes={"video_features": {2: "h_tok", 3: "w_tok"}, "rgb_frames": {2: "height", 3: "width"}},
        opset_version=17, dynamo=False,
    )
    subprocess.run([args.mnn_convert, "-f", "ONNX", "--modelFile", str(dwd_onnx), "--MNNModel", str(dwd_mnn),
                    "--bizCode", "pih3", "--weightQuantBits", str(args.quant_bits), "--weightQuantAsymmetric", "--weightQuantBlock", "128"], check=True)
    for tmp in args.output_dir.glob("_tmp_dwd_refiner*"):
        tmp.unlink(missing_ok=True)
    wt = Path(str(dwd_mnn) + ".weight")
    tot = (dwd_mnn.stat().st_size + (wt.stat().st_size if wt.exists() else 0)) / 1e6
    print(f"[OK] {dwd_mnn.name} total={tot:.1f} MB")

    # 4. Export 2-layer MiniMaxH3TokenRefiner (token_refiner_{tag}.mnn) from GGUF
    def load_gguf_tensor(name: str) -> torch.Tensor:
        arr = gguf.quants.dequantize(tmap[name].data, tmap[name].tensor_type).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr))

    refiner = MiniMaxH3TokenRefinerMNN().eval()
    with torch.no_grad():
        for i in range(2):
            p = f"token_refiner.blocks.{i}"
            blk = refiner.blocks[i]
            blk.norm1.copy_(load_gguf_tensor(f"{p}.norm1.weight"))
            blk.norm2.copy_(load_gguf_tensor(f"{p}.norm2.weight"))
            blk.q_norm.copy_(load_gguf_tensor(f"{p}.attn.q_norm.weight"))
            blk.k_norm.copy_(load_gguf_tensor(f"{p}.attn.k_norm.weight"))
            blk.qkv_proj.weight.copy_(load_gguf_tensor(f"{p}.attn.qkv_proj.weight"))
            blk.out_proj.weight.copy_(load_gguf_tensor(f"{p}.attn.out_proj.weight"))
            blk.fc1.weight.copy_(load_gguf_tensor(f"{p}.mlp.fc1.weight"))
            blk.fc2.weight.copy_(load_gguf_tensor(f"{p}.mlp.fc2.weight"))
        refiner.final_norm.copy_(load_gguf_tensor("token_refiner.final_norm.weight"))

    tr_onnx = args.output_dir / "_tmp_token_refiner.onnx"
    tr_mnn = args.output_dir / f"token_refiner_{tag}.mnn"
    torch.onnx.export(
        refiner,
        (torch.randn(1, 32, 5376),),
        str(tr_onnx),
        input_names=["text_embeds"],
        output_names=["refined_text"],
        dynamic_axes={"text_embeds": {1: "seq_len"}, "refined_text": {1: "seq_len"}},
        opset_version=17,
        dynamo=False,
    )
    subprocess.run(
        [args.mnn_convert, "-f", "ONNX", "--modelFile", str(tr_onnx), "--MNNModel", str(tr_mnn),
         "--bizCode", "pih3", "--weightQuantBits", str(args.quant_bits), "--weightQuantAsymmetric", "--weightQuantBlock", "128"],
        check=True,
    )
    for tmp in args.output_dir.glob("_tmp_token_refiner*"):
        tmp.unlink(missing_ok=True)
    tr_wt = Path(str(tr_mnn) + ".weight")
    tr_tot = (tr_mnn.stat().st_size + (tr_wt.stat().st_size if tr_wt.exists() else 0)) / 1e6
    print(f"[OK] {tr_mnn.name} total={tr_tot:.1f} MB")


if __name__ == "__main__":
    main()
