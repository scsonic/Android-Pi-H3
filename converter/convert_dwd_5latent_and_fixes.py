#!/usr/bin/env python3
"""Export P0-aligned Pi-H3 1.5 DWD 5-latent windowed modules, dit_out_proj_t04, and adaln_t_table.bin (with 0.999 bin).

Outputs (into --output-dir):
  1. dwd_attn_tile.mnn               (weightless 32-head head_dim=64 OpenCL attention kernel)
  2. dwd_in_int8.mnn                 (dwd_norm_out(t_v=1/7) + feature_expand [5376 -> 8192])
  3. dwd_register_tokens.bin         (raw FP32 [4, 2048] register_tokens)
  4. dwd_block_{0..7}_qkv_int8.mnn   (norm1 + to_qkv + QK RMSNorm -> [1, 32, L, 64] q, k, v)
  5. dwd_block_{0..7}_ffn_int8.mnn   (to_out*scale1 + norm2 + SwiGLU*scale2)
  6. dwd_out_first_int8.mnn          (norm_out + first_frame_proj_out [2048 -> 768] for block latent 0 -> 1 frame)
  7. dwd_out_rest_int8.mnn           (norm_out + proj_out [2048 -> 3072] for block latents 1..4 -> 4 frames each)
  8. dit_out_proj_t04_int8.mnn       (norm_out(t_a=0.4) + proj_out + audio_proj_out for Step 2 audio)
  9. adaln_t_table.bin               (updated with exact 0.999 cond bin + exact 2-step & 4-step bins)
"""
import argparse
import math
import struct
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
HIDDEN_SIZE = 5376


def lerp_temb(t_table: np.ndarray, t_val: float) -> np.ndarray:
    steps = t_table.shape[0] - 1
    pos = np.clip(t_val, 0.0, 1.0) * steps
    lo = min(int(math.floor(pos)), steps - 1)
    frac = pos - lo
    return t_table[lo] * (1.0 - frac) + t_table[lo + 1] * frac


class DwdAttnTileOp(nn.Module):
    """Weightless 32-head (dim=64) local-window / global attention op for SolH3DWDHead."""
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(float(SOL_HEAD_DIM))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v)


class DwdInOp(nn.Module):
    def __init__(self, dwd_scale: np.ndarray, dwd_shift: np.ndarray):
        super().__init__()
        self.register_buffer("dwd_scale", torch.from_numpy(dwd_scale.astype(np.float32)))
        self.register_buffer("dwd_shift", torch.from_numpy(dwd_shift.astype(np.float32)))
        self.feature_expand = nn.Linear(HIDDEN_SIZE, 8192, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, L, 5376] -> [1, L, 8192]
        h = F.layer_norm(x, (HIDDEN_SIZE,), eps=1e-5)
        h = h * (1.0 + self.dwd_scale) + self.dwd_shift
        return self.feature_expand(h)


class DwdBlockQkvOp(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.Parameter(torch.ones(SOL_DIM))
        self.to_qkv = nn.Linear(SOL_DIM, 3 * SOL_DIM, bias=True)

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor = None, eps: float = 1e-5) -> torch.Tensor:
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return y if w is None else y * w

    def forward(self, x: torch.Tensor):
        # x: [1, L, 2048] -> q, k, v: [1, 32, L, 64]
        B, L, _ = x.shape
        h = self.rms_norm(x, self.norm1)
        qkv = self.to_qkv(h).view(B, L, SOL_NUM_HEADS, 3, SOL_HEAD_DIM)
        q = self.rms_norm(qkv[:, :, :, 0, :]).transpose(1, 2)
        k = self.rms_norm(qkv[:, :, :, 1, :]).transpose(1, 2)
        v = qkv[:, :, :, 2, :].transpose(1, 2)
        return q, k, v


class DwdBlockFfnOp(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale1 = nn.Parameter(torch.ones(SOL_DIM))
        self.to_out = nn.Linear(SOL_DIM, SOL_DIM, bias=True)
        self.norm2 = nn.Parameter(torch.ones(SOL_DIM))
        self.scale2 = nn.Parameter(torch.ones(SOL_DIM))
        self.w1 = nn.Linear(SOL_DIM, 2 * SOL_DIM * 4, bias=True)
        self.w2 = nn.Linear(SOL_DIM * 4, SOL_DIM, bias=True)

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

    def forward(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        # x, attn_out: [1, L, 2048]
        x = x + self.to_out(attn_out) * self.scale1
        h2 = self.rms_norm(x, self.norm2)
        g, u = self.w1(h2).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u) * self.scale2


class DwdOutProjOp(nn.Module):
    def __init__(self, out_dim: int):
        super().__init__()
        self.norm_out = nn.LayerNorm(SOL_DIM, eps=1e-5)
        self.proj = nn.Linear(SOL_DIM, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm_out(x))


class DitOutProjAligned(nn.Module):
    def __init__(self, out_scale: np.ndarray, out_shift: np.ndarray):
        super().__init__()
        self.norm_w = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.register_buffer("out_scale", torch.from_numpy(out_scale.astype(np.float32)))
        self.register_buffer("out_shift", torch.from_numpy(out_shift.astype(np.float32)))
        self.proj_out = nn.Linear(HIDDEN_SIZE, 96, bias=True)
        self.audio_proj_out = nn.Linear(HIDDEN_SIZE, 32, bias=True)

    def forward(self, hidden_states: torch.Tensor):
        h = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.norm_w
        h = h * (1.0 + self.out_scale) + self.out_shift
        return self.proj_out(h), self.audio_proj_out(h)


def export_mnn(mnn_convert: str, onnx_path: Path, mnn_path: Path, quant_bits: int = 8):
    cmd = [mnn_convert, "-f", "ONNX", "--modelFile", str(onnx_path), "--MNNModel", str(mnn_path), "--bizCode", "pih3"]
    if quant_bits > 0:
        cmd += ["--weightQuantBits", str(quant_bits), "--weightQuantAsymmetric", "--weightQuantBlock", "128"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for tmp in onnx_path.parent.glob(onnx_path.stem + "*"):
        if tmp != mnn_path and not str(tmp).endswith(".mnn") and not str(tmp).endswith(".mnn.weight"):
            tmp.unlink(missing_ok=True)


def rebuild_adaln_table(gguf_path: Path, adapter_path: Path, out_bin: Path):
    """Rebuild adaln_t_table.bin with exact 2-step, 4-step, and cond (0.999) bins."""
    reader = gguf.GGUFReader(str(gguf_path), mode="r")
    tmap = {t.name: t for t in reader.tensors}
    t_table = gguf.quants.dequantize(tmap["adaln_t_table"].data, tmap["adaln_t_table"].tensor_type).astype(np.float32)
    if t_table.shape[0] == 8:
        t_table = t_table.T  # (1025, 8)

    # Exact bins for 2-step (0, 1/7, 0.4), 4-step (0.032258, 0.1, 0.117647, 0.307692, 1/3, 2/3), and cond (0.999, 1.0)
    t_bins = [
        0.0,
        1.0 / 31.0,       # 4-step video step 1 (shift=12)
        0.1,              # 4-step video step 2
        2.0 / 17.0,       # 4-step audio step 1 (shift=3)
        1.0 / 7.0,        # 2-step video step 1
        4.0 / 13.0,       # 4-step audio step 2
        1.0 / 3.0,        # 4-step video step 3
        0.4,              # 2-step audio step 1
        2.0 / 3.0,        # 4-step audio step 3
        0.999,            # cond video rows (I2VA / FL2VA)
        1.0,              # cond audio / fallback
    ]
    num_layers = 50
    num_bins = len(t_bins)
    tembs = np.stack([lerp_temb(t_table, tv) for tv in t_bins], axis=0)  # (B, 8)

    with safe_open(str(adapter_path), framework="numpy") as af:
        af_keys = set(af.keys())
        table = np.zeros((num_layers, num_bins, 3, 6, HIDDEN_SIZE), dtype=np.float32)
        for layer in range(num_layers):
            w_key = f"transformer_blocks.{layer}.adaln_proj.linear.weight"
            b_key = f"transformer_blocks.{layer}.adaln_proj.linear.bias"
            w = af.get_tensor(w_key).astype(np.float32)  # (96768, 8)
            if b_key in af_keys:
                b = af.get_tensor(b_key).astype(np.float32)
            else:
                gt = tmap[f"blocks.{layer}.adaln_proj.linear.bias"]
                b = gguf.quants.dequantize(gt.data, gt.tensor_type).astype(np.float32)
            # (B, 8) @ (8, 96768) + (96768,) -> (B, 3, 6, 5376)
            out = (tembs @ w.T) + b[None, :]
            table[layer] = out.reshape(num_bins, 3, 6, HIDDEN_SIZE).astype(np.float32)

    with open(out_bin, "wb") as f:
        f.write(struct.pack("<ii", num_layers, num_bins))
        f.write(np.asarray(t_bins, dtype=np.float32).tobytes())
        f.write(table.tobytes())
    print(f"[OK] {out_bin.name} (layers={num_layers}, bins={num_bins}, {out_bin.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mnn-convert", type=str, default="/Users/scsonic/miniconda3/bin/MNNConvert")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weightless DWD attention tile
    tile_onnx = args.output_dir / "_tmp_dwd_attn_tile.onnx"
    tile_mnn = args.output_dir / "dwd_attn_tile.mnn"
    torch.onnx.export(
        DwdAttnTileOp().eval(),
        (torch.randn(1, SOL_NUM_HEADS, 64, SOL_HEAD_DIM),
         torch.randn(1, SOL_NUM_HEADS, 128, SOL_HEAD_DIM),
         torch.randn(1, SOL_NUM_HEADS, 128, SOL_HEAD_DIM)),
        str(tile_onnx),
        input_names=["q", "k", "v"],
        output_names=["attn_out"],
        dynamic_axes={"q": {2: "q_len"}, "k": {2: "kv_len"}, "v": {2: "kv_len"}, "attn_out": {2: "q_len"}},
        opset_version=17,
        dynamo=False,
    )
    export_mnn(args.mnn_convert, tile_onnx, tile_mnn, quant_bits=0)
    print(f"[OK] {tile_mnn.name} ({tile_mnn.stat().st_size / 1e3:.1f} KB)")

    # 2. Rebuild adaln_t_table.bin (with 0.999 bin!)
    rebuild_adaln_table(args.gguf, args.adapter, args.output_dir / "adaln_t_table.bin")

    # Read adaln_t_table from GGUF
    reader = gguf.GGUFReader(str(args.gguf), mode="r")
    tmap = {t.name: t for t in reader.tensors}
    t_table = gguf.quants.dequantize(tmap["adaln_t_table"].data, tmap["adaln_t_table"].tensor_type).astype(np.float32)
    if t_table.shape[0] == 8:
        t_table = t_table.T

    temb_t17 = lerp_temb(t_table, 1.0 / 7.0)
    silu_t17 = temb_t17 / (1.0 + np.exp(-temb_t17))
    temb_t04 = lerp_temb(t_table, 0.4)

    with safe_open(str(args.adapter), framework="numpy") as f:
        def t(k):
            return f.get_tensor(k).astype(np.float32)

        # 3. dit_out_proj_t04_int8.mnn (Step 2 audio t_a=0.4)
        out_w = t("norm_out.linear.weight")
        out_b = t("norm_out.linear.bias")
        out_mod_04 = (out_w @ temb_t04) + out_b
        out_proj_04 = DitOutProjAligned(out_mod_04[HIDDEN_SIZE:], out_mod_04[:HIDDEN_SIZE]).eval()
        with torch.no_grad():
            out_proj_04.norm_w.copy_(torch.from_numpy(t("norm_out.norm.weight")))
            out_proj_04.proj_out.weight.copy_(torch.from_numpy(t("proj_out.weight")))
            out_proj_04.proj_out.bias.copy_(torch.from_numpy(t("proj_out.bias")))
            out_proj_04.audio_proj_out.weight.copy_(torch.from_numpy(t("audio_proj_out.weight")))
            out_proj_04.audio_proj_out.bias.copy_(torch.from_numpy(t("audio_proj_out.bias")))
        p04_onnx = args.output_dir / "_tmp_dit_out_proj_t04.onnx"
        p04_mnn = args.output_dir / "dit_out_proj_t04_int8.mnn"
        torch.onnx.export(
            out_proj_04, (torch.randn(1, 32, HIDDEN_SIZE),), str(p04_onnx),
            input_names=["hidden_states"], output_names=["video_vel", "audio_vel"],
            dynamic_axes={"hidden_states": {1: "seq_len"}, "video_vel": {1: "seq_len"}, "audio_vel": {1: "seq_len"}},
            opset_version=17, dynamo=False,
        )
        export_mnn(args.mnn_convert, p04_onnx, p04_mnn, quant_bits=8)
        print(f"[OK] {p04_mnn.name} ({p04_mnn.stat().st_size / 1e6:.2f} MB)")

        # 4. dwd_register_tokens.bin ([4, 2048] FP32)
        reg = t("dwd_pixel_refiner.register_tokens").reshape(4, SOL_DIM)
        reg_path = args.output_dir / "dwd_register_tokens.bin"
        reg.astype(np.float32).tofile(str(reg_path))
        print(f"[OK] {reg_path.name} ({reg_path.stat().st_size / 1e3:.1f} KB)")

        # 5. dwd_in_int8.mnn
        dwd_mod = (t("dwd_norm_out.linear.weight") @ silu_t17) + t("dwd_norm_out.linear.bias")
        dwd_in = DwdInOp(dwd_mod[:HIDDEN_SIZE], dwd_mod[HIDDEN_SIZE:]).eval()
        with torch.no_grad():
            dwd_in.feature_expand.weight.copy_(torch.from_numpy(t("dwd_pixel_refiner.feature_expand.weight")))
            dwd_in.feature_expand.bias.copy_(torch.from_numpy(t("dwd_pixel_refiner.feature_expand.bias")))
        in_onnx = args.output_dir / "_tmp_dwd_in.onnx"
        in_mnn = args.output_dir / "dwd_in_int8.mnn"
        torch.onnx.export(
            dwd_in, (torch.randn(1, 32, HIDDEN_SIZE),), str(in_onnx),
            input_names=["video_features"], output_names=["expanded"],
            dynamic_axes={"video_features": {1: "seq_len"}, "expanded": {1: "seq_len"}},
            opset_version=17, dynamo=False,
        )
        export_mnn(args.mnn_convert, in_onnx, in_mnn, quant_bits=8)
        print(f"[OK] {in_mnn.name} ({in_mnn.stat().st_size / 1e6:.1f} MB)")

        # 6. dwd_block_{0..7}_{qkv,ffn}_int8.mnn
        for i in range(8):
            p = f"dwd_pixel_refiner.blocks.{i}"
            qkv = DwdBlockQkvOp().eval()
            ffn = DwdBlockFfnOp().eval()
            with torch.no_grad():
                qkv.norm1.copy_(torch.from_numpy(t(f"{p}.norm1.weight")))
                qkv.to_qkv.weight.copy_(torch.from_numpy(t(f"{p}.attn.to_qkv.weight")))
                qkv.to_qkv.bias.copy_(torch.from_numpy(t(f"{p}.attn.to_qkv.bias")))
                ffn.scale1.copy_(torch.from_numpy(t(f"{p}.scale1")))
                ffn.to_out.weight.copy_(torch.from_numpy(t(f"{p}.attn.to_out.weight")))
                ffn.to_out.bias.copy_(torch.from_numpy(t(f"{p}.attn.to_out.bias")))
                ffn.norm2.copy_(torch.from_numpy(t(f"{p}.norm2.weight")))
                ffn.scale2.copy_(torch.from_numpy(t(f"{p}.scale2")))
                ffn.w1.weight.copy_(torch.from_numpy(t(f"{p}.ff.w1.weight")))
                ffn.w1.bias.copy_(torch.from_numpy(t(f"{p}.ff.w1.bias")))
                ffn.w2.weight.copy_(torch.from_numpy(t(f"{p}.ff.w2.weight")))
                ffn.w2.bias.copy_(torch.from_numpy(t(f"{p}.ff.w2.bias")))

            q_onnx = args.output_dir / f"_tmp_dwd_b{i}_qkv.onnx"
            q_mnn = args.output_dir / f"dwd_block_{i}_qkv_int8.mnn"
            torch.onnx.export(
                qkv, (torch.randn(1, 32, SOL_DIM),), str(q_onnx),
                input_names=["x"], output_names=["q", "k", "v"],
                dynamic_axes={"x": {1: "seq_len"}, "q": {2: "seq_len"}, "k": {2: "seq_len"}, "v": {2: "seq_len"}},
                opset_version=17, dynamo=False,
            )
            export_mnn(args.mnn_convert, q_onnx, q_mnn, quant_bits=8)

            f_onnx = args.output_dir / f"_tmp_dwd_b{i}_ffn.onnx"
            f_mnn = args.output_dir / f"dwd_block_{i}_ffn_int8.mnn"
            torch.onnx.export(
                ffn, (torch.randn(1, 32, SOL_DIM), torch.randn(1, 32, SOL_DIM)), str(f_onnx),
                input_names=["x", "attn_out"], output_names=["x_out"],
                dynamic_axes={"x": {1: "seq_len"}, "attn_out": {1: "seq_len"}, "x_out": {1: "seq_len"}},
                opset_version=17, dynamo=False,
            )
            export_mnn(args.mnn_convert, f_onnx, f_mnn, quant_bits=8)
            print(f"[OK] dwd_block_{i} qkv={q_mnn.stat().st_size/1e6:.1f}MB ffn={f_mnn.stat().st_size/1e6:.1f}MB")

        # 7. dwd_out_first_int8.mnn (768 -> 1 frame) & dwd_out_rest_int8.mnn (3072 -> 4 frames)
        for name, key_prefix, out_dim in [
            ("dwd_out_first_int8.mnn", "dwd_pixel_refiner.first_frame_proj_out", 3 * 1 * 16 * 16),
            ("dwd_out_rest_int8.mnn", "dwd_pixel_refiner.proj_out", 3 * 4 * 16 * 16),
        ]:
            op = DwdOutProjOp(out_dim).eval()
            with torch.no_grad():
                op.norm_out.weight.copy_(torch.from_numpy(t("dwd_pixel_refiner.norm_out.weight")))
                op.norm_out.bias.copy_(torch.from_numpy(t("dwd_pixel_refiner.norm_out.bias")))
                op.proj.weight.copy_(torch.from_numpy(t(f"{key_prefix}.weight")))
                op.proj.bias.copy_(torch.from_numpy(t(f"{key_prefix}.bias")))
            o_onnx = args.output_dir / f"_tmp_{name}.onnx"
            o_mnn = args.output_dir / name
            torch.onnx.export(
                op, (torch.randn(1, 32, SOL_DIM),), str(o_onnx),
                input_names=["x"], output_names=["pix"],
                dynamic_axes={"x": {1: "seq_len"}, "pix": {1: "seq_len"}},
                opset_version=17, dynamo=False,
            )
            export_mnn(args.mnn_convert, o_onnx, o_mnn, quant_bits=8)
            print(f"[OK] {o_mnn.name} ({o_mnn.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
