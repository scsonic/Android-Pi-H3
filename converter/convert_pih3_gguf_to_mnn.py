#!/usr/bin/env python3
"""
Pi-H3 1.5 (MiniMax-H3 FL2VA Pruned + 2-Step pi-Flow v2 + DWD)
Streaming Layer-by-Layer GGUF -> Split MNN INT4 Converter (Tiled OpenCL FlashAttention Ready).

Each DiT block is split into two MNN INT4 modules so Attention runs via OpenCL Q-tiled attn_tile.mnn
without ever allocating a [56, N, N] matrix (eliminates CL_INVALID_BUFFER_SIZE on Adreno!):
  - dit_block_XX_qkv_int4.mnn  (~60 MB): RMSNorm1 -> AdaLN1 -> qkv_proj -> QK RMSNorm
  - dit_block_XX_ffn_int4.mnn (~145 MB): out_proj -> res1 -> RMSNorm2 -> AdaLN2 -> SwiGLU FFN -> res2
"""

import argparse
import gc
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Dict, Optional

import numpy as np

NUM_LAYERS = 50
HIDDEN_SIZE = 5376
NUM_HEADS = 56
HEAD_DIM = 128
INNER_DIM = NUM_HEADS * HEAD_DIM  # 7168
FFN_DIM = 14336
VIDEO_PATCH_DIM = 96
AUDIO_IN_CHANNELS = 32
TEXT_DIM = 5120


def run_mnn_convert(onnx_path: Path, mnn_path: Path, quant_bits: int, mnn_convert_bin: str) -> None:
    cmd = [
        mnn_convert_bin,
        "-f", "ONNX",
        "--modelFile", str(onnx_path),
        "--MNNModel", str(mnn_path),
        "--bizCode", "pih3",
    ]
    if quant_bits in (4, 8):
        cmd += [
            "--weightQuantBits", str(quant_bits),
            "--weightQuantAsymmetric",
            "--weightQuantBlock", "128",
        ]
    else:
        cmd += ["--fp16"]
    subprocess.run(cmd, check=True)


def dequant_gguf_tensor(tensor) -> np.ndarray:
    import gguf
    return gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32)


def lerp_temb(t_table: np.ndarray, t_val: float) -> np.ndarray:
    steps = t_table.shape[0] - 1
    pos = np.clip(t_val, 0.0, 1.0) * steps
    lo = min(int(math.floor(pos)), steps - 1)
    frac = pos - lo
    return t_table[lo] * (1.0 - frac) + t_table[lo + 1] * frac


def export_adaln_table(reader, adapter_path: Optional[Path], output_dir: Path, num_layers: int = NUM_LAYERS) -> Path:
    """
    Precompute exact AdaLN modulation [num_layers, num_bins, 3_modalities, 6, 5376]
    at transformer timesteps t = 1 - sigma (official pi-H3 1.5 schedule:
      2-step: video t in {0.0, 1/7}, audio t in {0.0, 0.4}, text t = 1.0;
      4-step: video t in {0.0, 0.0322, 0.0811, 0.1818}, audio t in {0.0, 0.1176, 0.2609, 0.4615}).
    """
    t_bins = np.array([0.0, 1.0 / 7.0, 0.4, 1.0, 0.032258, 0.081081, 0.181818, 0.117647, 0.260870, 0.461538], dtype=np.float32)
    table_path = output_dir / "adaln_t_table.bin"
    tmap = {t.name: t for t in reader.tensors}

    t_table = dequant_gguf_tensor(tmap["adaln_t_table"])
    if t_table.shape[0] == 8:
        t_table = t_table.T  # (1025, 8)

    adapter_f = None
    if adapter_path and adapter_path.exists():
        from safetensors import safe_open
        adapter_f = safe_open(str(adapter_path), framework="numpy")

    with open(table_path, "wb") as f:
        f.write(struct.pack("<ii", num_layers, len(t_bins)))
        f.write(t_bins.tobytes())
        for layer_idx in range(num_layers):
            buf = np.zeros((len(t_bins), 3, 6, HIDDEN_SIZE), dtype=np.float32)
            w_key = f"blocks.{layer_idx}.adaln_proj.linear.weight"
            b_key = f"blocks.{layer_idx}.adaln_proj.linear.bias"
            ad_w_key = f"transformer_blocks.{layer_idx}.adaln_proj.linear.weight"
            ad_b_key = f"transformer_blocks.{layer_idx}.adaln_proj.linear.bias"

            w = dequant_gguf_tensor(tmap[w_key])
            if w.shape[0] == 8:
                w = w.T  # (96768, 8)
            if adapter_f is not None and ad_w_key in adapter_f.keys():
                w = adapter_f.get_tensor(ad_w_key).astype(np.float32)
            b = dequant_gguf_tensor(tmap[b_key]) if b_key in tmap else np.zeros(96768, dtype=np.float32)
            if adapter_f is not None and ad_b_key in adapter_f.keys():
                b = adapter_f.get_tensor(ad_b_key).astype(np.float32)
            for bi, t_val in enumerate(t_bins):
                temb = lerp_temb(t_table, float(t_val))
                mod_vec = (w @ temb) + b  # (96768,) = (3_modalities, 6, 5376)
                buf[bi] = mod_vec.reshape(3, 6, HIDDEN_SIZE)
            f.write(buf.tobytes())

    print(f"[AdaLN] Wrote {table_path.name} ({table_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return table_path


def load_gguf_layer_weights(tmap: Dict, layer_idx: int) -> Dict[str, np.ndarray]:
    prefix = f"blocks.{layer_idx}."
    out: Dict[str, np.ndarray] = {}
    for name, tensor in tmap.items():
        if name.startswith(prefix):
            out[name[len(prefix):]] = dequant_gguf_tensor(tensor)
    return out


def merge_pih3_lora_into_layer(weights: Dict[str, np.ndarray], adapter_f, layer_idx: int) -> Dict[str, np.ndarray]:
    if adapter_f is None:
        return weights
    key_map = {
        "attn.to_out.0": "attn.out_proj.weight",
        "ff.net.0.proj": "mlp.fc1.weight",
        "ff.net.2": "mlp.fc2.weight",
    }
    prefix = f"transformer_blocks.{layer_idx}."
    adapter_keys = set(adapter_f.keys())
    merged = 0
    overwritten = 0
    for ad_sub, gguf_key in key_map.items():
        ka = f"{prefix}{ad_sub}.lora_A.weight"
        kb = f"{prefix}{ad_sub}.lora_B.weight"
        kw = f"{prefix}{ad_sub}.weight"
        if kw in adapter_keys and gguf_key in weights:
            # Blocks 46..49 in pi-H3 1.5 DWD are FULL-WEIGHT fine-tuned for the pixel refiner!
            full_w = adapter_f.get_tensor(kw).astype(np.float32)
            if ad_sub == "ff.net.0.proj":
                half = full_w.shape[0] // 2
                full_w = np.concatenate([full_w[half:], full_w[:half]], axis=0)
            w = weights[gguf_key]
            if full_w.shape == w.shape:
                weights[gguf_key] = full_w
                overwritten += 1
            elif full_w.T.shape == w.shape:
                weights[gguf_key] = full_w.T
                overwritten += 1
        elif ka in adapter_keys and kb in adapter_keys and gguf_key in weights:
            A = adapter_f.get_tensor(ka).astype(np.float32)
            B = adapter_f.get_tensor(kb).astype(np.float32)
            delta = B @ A
            # Diffusers SwiGLU (ff.net.0.proj) stores [value; gate], whereas GGUF mlp.fc1 stores [gate; value]!
            if ad_sub == "ff.net.0.proj":
                half = delta.shape[0] // 2
                delta = np.concatenate([delta[half:], delta[:half]], axis=0)
            w = weights[gguf_key]
            if delta.shape == w.shape:
                weights[gguf_key] = w + delta
                merged += 1
            elif delta.T.shape == w.shape:
                weights[gguf_key] = w + delta.T
                merged += 1
    print(f"  [Layer {layer_idx:02d}] Merged {merged}/3 LoRA, Overwrote {overwritten}/3 full-weight DWD matrices", flush=True)
    return weights


def export_split_block(block_idx: int, weights: Dict[str, np.ndarray], output_dir: Path, quant_bits: int, mnn_convert_bin: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BlockQkv(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1_w = nn.Parameter(torch.ones(HIDDEN_SIZE))
            self.qkv_proj = nn.Linear(HIDDEN_SIZE, INNER_DIM * 3, bias=False)
            self.q_norm = nn.Parameter(torch.ones(HEAD_DIM))
            self.k_norm = nn.Parameter(torch.ones(HEAD_DIM))

        @staticmethod
        def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        def forward(self, hidden_states, adaln_mod, modality_ids):
            B, N, _ = hidden_states.shape
            mod = adaln_mod[modality_ids.long()].unsqueeze(0)  # [1, N, 6, D]
            shift_msa = mod[:, :, 0, :]
            scale_msa = mod[:, :, 1, :]
            h = self.rms_norm(hidden_states, self.norm1_w)
            h = h * (1.0 + scale_msa) + shift_msa
            q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
            q = self.rms_norm(q.view(B, N, NUM_HEADS, HEAD_DIM), self.q_norm).transpose(1, 2)
            k = self.rms_norm(k.view(B, N, NUM_HEADS, HEAD_DIM), self.k_norm).transpose(1, 2)
            v = v.view(B, N, NUM_HEADS, HEAD_DIM).transpose(1, 2)
            return q, k, v

    class BlockFfn(nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = nn.Linear(INNER_DIM, HIDDEN_SIZE, bias=False)
            self.norm2_w = nn.Parameter(torch.ones(HIDDEN_SIZE))
            self.fc1 = nn.Linear(HIDDEN_SIZE, 2 * FFN_DIM, bias=False)
            self.fc2 = nn.Linear(FFN_DIM, HIDDEN_SIZE, bias=False)

        @staticmethod
        def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        def forward(self, hidden_states, attn_out, adaln_mod, modality_ids):
            mod = adaln_mod[modality_ids.long()].unsqueeze(0)  # [1, N, 6, D]
            gate_msa = mod[:, :, 2, :]
            shift_mlp = mod[:, :, 3, :]
            scale_mlp = mod[:, :, 4, :]
            gate_mlp = mod[:, :, 5, :]
            hidden_states = hidden_states + gate_msa * self.out_proj(attn_out)
            h2 = self.rms_norm(hidden_states, self.norm2_w)
            h2 = h2 * (1.0 + scale_mlp) + shift_mlp
            g, u = self.fc1(h2).chunk(2, dim=-1)
            return hidden_states + gate_mlp * self.fc2(F.silu(g) * u)

    qkv_m = BlockQkv().eval()
    ffn_m = BlockFfn().eval()
    with torch.no_grad():
        def assign(p: torch.Tensor, k: str):
            arr = weights[k]
            p.copy_(torch.from_numpy(arr if tuple(arr.shape) == tuple(p.shape) else arr.T))

        assign(qkv_m.norm1_w, "norm1.weight")
        assign(qkv_m.qkv_proj.weight, "attn.qkv_proj.weight")
        assign(qkv_m.q_norm, "attn.q_norm.weight")
        assign(qkv_m.k_norm, "attn.k_norm.weight")

        assign(ffn_m.out_proj.weight, "attn.out_proj.weight")
        assign(ffn_m.norm2_w, "norm2.weight")
        assign(ffn_m.fc1.weight, "mlp.fc1.weight")
        assign(ffn_m.fc2.weight, "mlp.fc2.weight")

    tag = f"int{quant_bits}"
    dummy_n = 32

    # 1. QKV
    qkv_onnx = output_dir / f"_tmp_b{block_idx:02d}_qkv.onnx"
    qkv_mnn = output_dir / f"dit_block_{block_idx:02d}_qkv_{tag}.mnn"
    torch.onnx.export(
        qkv_m,
        (torch.randn(1, dummy_n, HIDDEN_SIZE), torch.randn(3, 6, HIDDEN_SIZE), torch.zeros(dummy_n, dtype=torch.int32)),
        str(qkv_onnx),
        input_names=["hidden_states", "adaln_mod", "modality_ids"],
        output_names=["q", "k", "v"],
        dynamic_axes={"hidden_states": {1: "seq_len"}, "modality_ids": {0: "seq_len"},
                      "q": {2: "seq_len"}, "k": {2: "seq_len"}, "v": {2: "seq_len"}},
        opset_version=17, dynamo=False,
    )
    run_mnn_convert(qkv_onnx, qkv_mnn, quant_bits, mnn_convert_bin)
    qkv_onnx.unlink(missing_ok=True)

    # 2. FFN
    ffn_onnx = output_dir / f"_tmp_b{block_idx:02d}_ffn.onnx"
    ffn_mnn = output_dir / f"dit_block_{block_idx:02d}_ffn_{tag}.mnn"
    torch.onnx.export(
        ffn_m,
        (torch.randn(1, dummy_n, HIDDEN_SIZE), torch.randn(1, dummy_n, INNER_DIM),
         torch.randn(3, 6, HIDDEN_SIZE), torch.zeros(dummy_n, dtype=torch.int32)),
        str(ffn_onnx),
        input_names=["hidden_states", "attn_out", "adaln_mod", "modality_ids"],
        output_names=["hidden_out"],
        dynamic_axes={"hidden_states": {1: "seq_len"}, "attn_out": {1: "seq_len"},
                      "modality_ids": {0: "seq_len"}, "hidden_out": {1: "seq_len"}},
        opset_version=17, dynamo=False,
    )
    run_mnn_convert(ffn_onnx, ffn_mnn, quant_bits, mnn_convert_bin)
    ffn_onnx.unlink(missing_ok=True)

    del qkv_m, ffn_m
    gc.collect()
    return qkv_mnn, ffn_mnn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quant-bits", type=int, default=4, choices=[4, 8, 16])
    parser.add_argument("--mnn-convert", type=str, default=shutil.which("MNNConvert") or "/Users/scsonic/miniconda3/bin/MNNConvert")
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--end-layer", type=int, default=NUM_LAYERS)
    parser.add_argument("--force-adaln", action="store_true")
    parser.add_argument("--push-to-phone", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import gguf
    reader = gguf.GGUFReader(str(args.gguf), mode="r")
    tmap = {t.name: t for t in reader.tensors}

    adapter_f = None
    if args.adapter and args.adapter.exists():
        from safetensors import safe_open
        adapter_f = safe_open(str(args.adapter), framework="numpy")

    phone_dir = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN/"

    if args.start_layer == 0 or args.force_adaln:
        adaln_bin = export_adaln_table(reader, args.adapter, args.output_dir, NUM_LAYERS)
        if args.push_to_phone:
            subprocess.run(["adb", "push", str(adaln_bin), phone_dir], check=True)

    for layer_idx in range(args.start_layer, min(args.end_layer, NUM_LAYERS)):
        print(f"\n=== Converting Split DiT Layer {layer_idx:02d}/{NUM_LAYERS - 1} ===", flush=True)
        w = load_gguf_layer_weights(tmap, layer_idx)
        w = merge_pih3_lora_into_layer(w, adapter_f, layer_idx)
        qkv_mnn, ffn_mnn = export_split_block(layer_idx, w, args.output_dir, args.quant_bits, args.mnn_convert)
        print(f"  -> {qkv_mnn.name} ({qkv_mnn.stat().st_size/1e6:.1f} MB) + {ffn_mnn.name} ({ffn_mnn.stat().st_size/1e6:.1f} MB)", flush=True)
        if args.push_to_phone:
            subprocess.run(["adb", "push", str(qkv_mnn), str(ffn_mnn), phone_dir], check=True)
            # Remove old monolithic or int4 split blocks on phone when upgrading to int8
            if args.quant_bits == 8:
                subprocess.run(["adb", "shell", f"rm -f {phone_dir}dit_block_{layer_idx:02d}_int4.mnn {phone_dir}dit_block_{layer_idx:02d}_qkv_int4.mnn {phone_dir}dit_block_{layer_idx:02d}_ffn_int4.mnn"], check=False)
            else:
                subprocess.run(["adb", "shell", f"rm -f {phone_dir}dit_block_{layer_idx:02d}_int4.mnn"], check=False)
        del w
        gc.collect()

    print("\n[ALL DONE] Split QKV+FFN 50-layer conversion complete!", flush=True)


if __name__ == "__main__":
    main()
