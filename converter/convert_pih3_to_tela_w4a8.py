#!/usr/bin/env python3
"""Convert a MiniMax-H3 / pi-H3 (2-step or 4-step) safetensors checkpoint into
Tela-compatible self-contained W4A8 INT4 safetensors (Walsh-Hadamard rotated,
per-group INT4 q_weight + FP16 w_scale) for direct streaming on PiH3-Native.

Note: Official `sfumato-ai/MiniMax-H3-INT4` checkpoints (e.g.
`dit/minimax-h3-ref2va-int4.safetensors` and `dit/minimax-h3-fl2va-int4.safetensors`)
are ALREADY in this exact format and can be loaded directly with zero conversion!
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from safetensors import safe_open


def walsh_hadamard_rows(x: np.ndarray) -> np.ndarray:
    """In-group normalized Walsh-Hadamard Transform along the last axis (power of 2)."""
    g = x.shape[-1]
    out = x.astype(np.float32, copy=True)
    step = 1
    while step < g:
        out = out.reshape(*out.shape[:-1], g // (2 * step), 2, step)
        u = out[..., 0, :].copy()
        v = out[..., 1, :]
        out[..., 0, :] = u + v
        out[..., 1, :] = u - v
        out = out.reshape(*x.shape)
        step *= 2
    out *= 1.0 / math.sqrt(g)
    return out


def quantize_w4a8_matrix(w_f32: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K] FP32 weight -> Tela W4A8 (q_weight U8 [N, K/2], w_scale F16 [N, K/G])."""
    N, K = w_f32.shape
    assert K % group_size == 0, f"K={K} must be divisible by group_size={group_size}"
    groups = K // group_size
    w_grp = w_f32.reshape(N, groups, group_size)
    w_rot = walsh_hadamard_rows(w_grp)
    max_abs = np.max(np.abs(w_rot), axis=-1, keepdims=True)
    scale = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float32)
    inv_scale = np.where(max_abs > 1e-8, 7.0 / max_abs, 0.0).astype(np.float32)
    q = np.clip(np.rint(w_rot * inv_scale), -8, 7).astype(np.int8).reshape(N, K)

    # Pack 2 signed 4-bit values per uint8 (low nibble = even col, high nibble = odd col)
    q_lo = (q[:, 0::2] & 0x0F).astype(np.uint8)
    q_hi = ((q[:, 1::2] & 0x0F).astype(np.uint8)) << 4
    q_packed = q_lo | q_hi
    w_scale_f16 = scale.squeeze(-1).astype(np.float16)
    return q_packed, w_scale_f16


def is_dit_block_linear(key: str) -> bool:
    if not key.endswith(".weight"):
        return False
    return any(
        tag in key
        for tag in (".attn.qkv_proj.weight", ".attn.o_proj.weight", ".ffn.gate_up_proj.weight", ".ffn.down_proj.weight")
    )


def convert(src_path: Path, dst_path: Path, group_size: int = 128):
    print(f"Converting {src_path} -> {dst_path} (Tela W4A8 INT4, group_size={group_size})...")
    header = {"__metadata__": {"format": "tela-w4a8-int4", "group_size": str(group_size)}}
    blobs = []
    offset = 0

    def add_tensor(name: str, arr: np.ndarray, dtype_str: str):
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)

    with safe_open(str(src_path), framework="numpy") as f:
        keys = sorted(f.keys())
        for idx, k in enumerate(keys):
            arr = f.get_tensor(k)
            if is_dit_block_linear(k) and arr.ndim == 2:
                pfx = k[: -len(".weight")]
                qw, ws = quantize_w4a8_matrix(arr.astype(np.float32), group_size=group_size)
                add_tensor(pfx + ".q_weight", qw, "U8")
                add_tensor(pfx + ".w_scale", ws, "F16")
                if idx % 20 == 0:
                    print(f"  [{idx+1}/{len(keys)}] quantized {pfx} {arr.shape} -> {qw.nbytes/1e6:.2f} MB")
            else:
                dt = {
                    np.dtype("float32"): "F32",
                    np.dtype("float16"): "F16",
                    np.dtype("int32"): "I32",
                    np.dtype("int64"): "I64",
                    np.dtype("uint8"): "U8",
                }.get(arr.dtype, "F32")
                if dt == "F32" and arr.dtype != np.float32:
                    arr = arr.astype(np.float32)
                add_tensor(k, arr, dt)

    hdr_bytes = json.dumps(header).encode("utf-8")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "wb") as out:
        out.write(struct.pack("<Q", len(hdr_bytes)))
        out.write(hdr_bytes)
        for b in blobs:
            out.write(b)
    print(f"Done! Wrote {dst_path} ({(8 + len(hdr_bytes) + offset)/1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--group-size", type=int, default=128)
    args = ap.parse_args()
    convert(args.src, args.dst, args.group_size)


if __name__ == "__main__":
    main()
