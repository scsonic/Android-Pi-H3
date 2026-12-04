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


class AttnTileOp(nn.Module):
    """Weightless Q-tiled Attention executed on Adreno OpenCL without allocating [56, N, N]."""
    def forward(self, q_chunk: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q_chunk: [1, 56, Bq, 128], k: [1, 56, N, 128], v: [1, 56, N, 128]
        scale = 1.0 / math.sqrt(128.0)
        scores = torch.matmul(q_chunk, k.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v)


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, L, 2048] (includes 5 global tokens appended at the end)
        B, L, D = x.shape
        h = self.rms_norm(x, self.norm1)
        # Official SolH3Block: qkv = to_qkv(h).view(B, L, heads, 3, head_dim)
        qkv = self.to_qkv(h).view(B, L, SOL_NUM_HEADS, 3, SOL_HEAD_DIM)
        q = self.rms_norm(qkv[:, :, :, 0, :]).transpose(1, 2)  # [B, 32, L, 64]
        k = self.rms_norm(qkv[:, :, :, 1, :]).transpose(1, 2)
        v = qkv[:, :, :, 2, :].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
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
        # 1. Apply MiniMaxH3DWDAdaLayerNormOut (RMSNorm without affine + scale/shift)
        h = video_features * torch.rsqrt(video_features.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        h = h * (1.0 + self.dwd_scale) + self.dwd_shift

        # 2. Expand to 2x2 Sol tokens of dim 2048 in (Ht*2, Wt*2) spatial grid
        x = self.feature_expand(h)  # [1, 1, Ht, Wt, 8192]
        x = x.view(B, T, Ht, Wt, 2, 2, SOL_DIM).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, Ht * 2 * Wt * 2, SOL_DIM)

        # 3. Append 5 global tokens (4 pretrained register_tokens + 1 zero class token)
        g = torch.cat([self.register_tokens, torch.zeros(1, 1, SOL_DIM, dtype=x.dtype, device=x.device)], dim=1)
        xg = torch.cat([x, g], dim=1)
        for blk in self.blocks:
            xg = blk(xg)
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

    # 2. Export dit_out_proj_int4.mnn
    out_onnx = args.output_dir / "_tmp_dit_out_proj.onnx"
    out_mnn = args.output_dir / "dit_out_proj_int4.mnn"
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

    # 3. Export aligned dwd_refiner_int4.mnn
    dwd_onnx = args.output_dir / "_tmp_dwd_refiner.onnx"
    dwd_mnn = args.output_dir / "dwd_refiner_int4.mnn"
    torch.onnx.export(
        dwd, (torch.randn(1, 1, 4, 4, 5376),), str(dwd_onnx),
        input_names=["video_features"], output_names=["rgb_frames"],
        dynamic_axes={"video_features": {2: "h_tok", 3: "w_tok"}, "rgb_frames": {2: "height", 3: "width"}},
        opset_version=17, dynamo=False,
    )
    subprocess.run([args.mnn_convert, "-f", "ONNX", "--modelFile", str(dwd_onnx), "--MNNModel", str(dwd_mnn),
                    "--bizCode", "pih3", "--weightQuantBits", "4", "--weightQuantAsymmetric", "--weightQuantBlock", "128"], check=True)
    for tmp in args.output_dir.glob("_tmp_dwd_refiner*"):
        tmp.unlink(missing_ok=True)
    wt = Path(str(dwd_mnn) + ".weight")
    tot = (dwd_mnn.stat().st_size + (wt.stat().st_size if wt.exists() else 0)) / 1e6
    print(f"[OK] {dwd_mnn.name} total={tot:.1f} MB")


if __name__ == "__main__":
    main()
