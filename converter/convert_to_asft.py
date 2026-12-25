#!/usr/bin/env python3
"""
ASFT (Android SafeTensors) v2 Converter
---------------------------------------
Converts INT4 W4A8 SafeTensors checkpoints (e.g., MiniMax-H3 FL2VA / Ref2VA + optional
pi-H3 DWD or AnyFlow2 adapter) into a single self-contained `.asft` v2 container.

ASFT is an Android-optimized tensor container inspired by SafeTensors, featuring:
  - 4KB page-aligned storage for direct UFS/NVMe sequential streaming (MADV_SEQUENTIAL)
  - Per-layer self-contained contiguous blobs for low-RAM layer-by-layer streaming
  - Pre-transposed SoA weight layouts: uint4[K/32, N] (offset-binary +8) + half[K/256, N]
  - Fixed 4KB C struct header + binary TOC (zero JSON parsing overhead on mobile)
  - Unified heterogeneous backend support: ARM64 CPU (SDOT/i8mm), OpenCL, Vulkan 1.3 (dp4a),
    and Qualcomm Hexagon NPU (QNN HTP) all consume the exact same `.asft` file!
"""

import argparse
import json
import mmap
import os
import struct
import time
import numpy as np

ASFT_MAGIC = 0x3230303054465341  # "ASFT0002" LE
ASFT_VERSION = 2
PAGE_ALIGN = 4096

# Dtype enum matching pih3::Dtype
DTYPE_MAP = {"F32": 0, "F16": 1, "BF16": 2, "U8": 3, "I8": 4}


def align_up(x: int, a: int = 256) -> int:
    return (x + a - 1) & ~(a - 1)


def bf16_bytes_to_f16(raw: memoryview) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float16)


def load_st_header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def read_tv(mm: mmap.mmap, base: int, hdr: dict, key: str):
    info = hdr[key]
    a, b = info["data_offsets"]
    return memoryview(mm)[base + a : base + b], info["shape"], info["dtype"]


def pack_linear_soa(mm, base, hdr, prefix: str):
    # 1. q_weight: [N, K/2] uint8 -> XOR 0x88 (shifts signed 4-bit nibbles [-8..7] by +8 to [0..15])
    #    then transpose [N, K/32, 16] -> [K/32, N, 16] contiguous uint4[K/32, N] for 128-bit coalesced loads!
    q_raw, q_shape, _ = read_tv(mm, base, hdr, f"{prefix}.q_weight")
    N, half_K = q_shape
    K = half_K * 2
    assert K % 256 == 0, f"K={K} must be multiple of 256"
    kb = K // 32
    q_arr = np.bitwise_xor(np.frombuffer(q_raw, dtype=np.uint8), np.uint8(0x88)).reshape(N, kb, 16)
    q_soa = np.ascontiguousarray(np.transpose(q_arr, (1, 0, 2)))

    # 2. w_scale: [N, K/256] -> [K/256, N] F16
    s_raw, s_shape, s_dtype = read_tv(mm, base, hdr, f"{prefix}.w_scale")
    if s_dtype == "F16":
        s_arr = np.frombuffer(s_raw, dtype=np.float16).reshape(s_shape)
    elif s_dtype == "BF16":
        s_arr = bf16_bytes_to_f16(s_raw).reshape(s_shape)
    else:
        s_arr = np.frombuffer(s_raw, dtype=np.float32).astype(np.float16).reshape(s_shape)
    s_soa = np.ascontiguousarray(np.transpose(s_arr, (1, 0)))

    # 3. smooth_scale: [K] -> FP16
    sm_raw, _, sm_dtype = read_tv(mm, base, hdr, f"{prefix}.smooth_scale")
    sm_f16 = bf16_bytes_to_f16(sm_raw) if sm_dtype == "BF16" else np.frombuffer(sm_raw, dtype=np.float16)

    # 4. lora_down: [R, K] -> FP16
    ld_raw, ld_shape, ld_dtype = read_tv(mm, base, hdr, f"{prefix}.lora_down")
    R = ld_shape[0]
    ld_f16 = (bf16_bytes_to_f16(ld_raw) if ld_dtype == "BF16" else np.frombuffer(ld_raw, dtype=np.float16)).reshape(R, K)

    # 5. lora_up: [N, R] -> [R, N] FP16 (coalesced for NEON FP16 SAXPY / GPU epilogue)
    lu_raw, _, lu_dtype = read_tv(mm, base, hdr, f"{prefix}.lora_up")
    lu_f16 = (bf16_bytes_to_f16(lu_raw) if lu_dtype == "BF16" else np.frombuffer(lu_raw, dtype=np.float16)).reshape(N, R)
    lu_soa = np.ascontiguousarray(np.transpose(lu_f16, (1, 0)))

    return {
        "N": N, "K": K, "group_size": 256, "svd_rank": R,
        "q_soa": q_soa.tobytes(),
        "s_soa": s_soa.tobytes(),
        "sm_f16": np.ascontiguousarray(sm_f16).tobytes(),
        "ld_f16": np.ascontiguousarray(ld_f16).tobytes(),
        "lu_soa": lu_soa.tobytes(),
    }


def convert_to_asft(input_path: str, output_path: str, adapter_path: str = "", max_layers: int = 50):
    t0 = time.time()
    hdr, data_base = load_st_header(input_path)
    is_ref2va = 1 if "ref2va" in os.path.basename(input_path).lower() else 0

    ad_hdr, ad_base, ad_fin, ad_mm = None, 0, None, None
    has_adapter = 0
    has_dwd = 0
    if adapter_path:
        ad_hdr, ad_base = load_st_header(adapter_path)
        ad_fin = open(adapter_path, "rb")
        ad_mm = mmap.mmap(ad_fin.fileno(), 0, access=mmap.ACCESS_READ)
        has_adapter = 1
        if "dwd_pixel_refiner.blocks.0.attn.to_qkv.weight" in ad_hdr:
            has_dwd = 1

    num_layers = 0
    for i in range(max_layers):
        if f"blocks.{i}.attn.qkv_proj.q_weight" in hdr:
            num_layers += 1
        else:
            break
    assert num_layers > 0, "No blocks.*.attn.qkv_proj.q_weight found"

    print(f"[ASFT] Packing {num_layers} layers -> {output_path} (ref2va={is_ref2va}, adapter={has_adapter}, dwd={has_dwd})", flush=True)

    toc_entries = []  # (name, abs_offset, byte_len, dtype_id, shape_list)

    with open(input_path, "rb") as fin, open(output_path, "wb") as fout:
        mm = mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ)
        fout.write(b"\x00" * PAGE_ALIGN)
        layers_offset = PAGE_ALIGN

        descs = None
        layer_stride = 0

        # 1. Pack 4KB-aligned Coalesced SoA W4A8 per-layer blobs
        for i in range(num_layers):
            lt0 = time.time()
            cur_blob = bytearray()
            cur_descs = []
            for sub in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]:
                p = pack_linear_soa(mm, data_base, hdr, f"blocks.{i}.{sub}")

                def append_aligned(buf: bytes) -> int:
                    off = align_up(len(cur_blob), 256)
                    if off > len(cur_blob):
                        cur_blob.extend(b"\x00" * (off - len(cur_blob)))
                    cur_blob.extend(buf)
                    return off

                q_off = append_aligned(p["q_soa"])
                s_off = append_aligned(p["s_soa"])
                sm_off = append_aligned(p["sm_f16"])
                ld_off = append_aligned(p["ld_f16"])
                lu_off = append_aligned(p["lu_soa"])
                cur_descs.append((
                    p["N"], p["K"], p["group_size"], p["svd_rank"],
                    q_off, len(p["q_soa"]), s_off, len(p["s_soa"]),
                    sm_off, ld_off, lu_off
                ))

            padded_len = align_up(len(cur_blob), PAGE_ALIGN)
            cur_blob.extend(b"\x00" * (padded_len - len(cur_blob)))
            if descs is None:
                descs = cur_descs
                layer_stride = padded_len
            else:
                assert padded_len == layer_stride
            fout.write(cur_blob)
            if i == 0 or (i + 1) % 10 == 0 or i == num_layers - 1:
                print(f"  [DiT] packed layer {i+1}/{num_layers} ({layer_stride/(1024*1024):.1f} MiB/layer, {time.time()-lt0:.2f}s)", flush=True)

        def write_aux_tensor(canon_name: str, src_mm, src_base: int, src_hdr: dict, src_key: str):
            raw, shape, dtype_str = read_tv(src_mm, src_base, src_hdr, src_key)
            if dtype_str not in DTYPE_MAP:
                return
            pos = fout.tell()
            aligned = align_up(pos, 64)
            if aligned > pos:
                fout.write(b"\x00" * (aligned - pos))
            fout.write(raw)
            toc_entries.append((canon_name, aligned, len(raw), DTYPE_MAP[dtype_str], shape))

        # 2. Pack all non-W4A8 base tensors (Global, TokenRefiner, Norms, AdaLN, FinalLayer)
        skip_suffixes = (".q_weight", ".w_scale", ".smooth_scale", ".lora_down", ".lora_up", ".comfy_quant")
        for k in sorted(hdr.keys()):
            if k == "__metadata__":
                continue
            if k.startswith("blocks.") and k.endswith(skip_suffixes):
                continue
            canon = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
            write_aux_tensor(canon, mm, data_base, hdr, k)

        # 3. Pack all Adapter tensors (LoRAs, Overlays, FinalLayer overrides, SolH3DWDHead)
        if ad_hdr is not None:
            ad_count = 0
            for k in sorted(ad_hdr.keys()):
                if k == "__metadata__":
                    continue
                canon = k[len("model.diffusion_model."):] if k.startswith("model.diffusion_model.") else k
                write_aux_tensor(canon, ad_mm, ad_base, ad_hdr, k)
                ad_count += 1
            print(f"  [Adapter + DWD] packed {ad_count} tensors", flush=True)

        # 4. Write 4KB-aligned Binary TOC
        pos = fout.tell()
        toc_offset = align_up(pos, PAGE_ALIGN)
        if toc_offset > pos:
            fout.write(b"\x00" * (toc_offset - pos))

        for name, off, nbytes, dtype_id, shape in toc_entries:
            name_b = name.encode("utf-8")[:95]
            name_padded = name_b + b"\x00" * (96 - len(name_b))
            sh = list(shape) + [0] * (4 - len(shape))
            entry = struct.pack("<96sQQIIIIII", name_padded, off, nbytes, dtype_id, len(shape), sh[0], sh[1], sh[2], sh[3])
            fout.write(entry)

        end_pos = fout.tell()
        end_aligned = align_up(end_pos, PAGE_ALIGN)
        if end_aligned > end_pos:
            fout.write(b"\x00" * (end_aligned - end_pos))

        mm.close()
        if ad_mm is not None:
            ad_mm.close()
            ad_fin.close()

        # 5. Write fixed 4KB ASFT v2 header at offset 0
        flags = (is_ref2va & 1) | ((has_dwd & 1) << 1) | ((has_adapter & 1) << 2)
        header_buf = bytearray(PAGE_ALIGN)
        struct.pack_into(
            "<QIIIIIIQQQII", header_buf, 0,
            ASFT_MAGIC, ASFT_VERSION, num_layers,
            5376, 7168, 14336, flags,
            layers_offset, layer_stride,
            toc_offset, len(toc_entries), 0
        )
        off = 64
        for d in descs:
            struct.pack_into("<IIIIQQQQQQQ", header_buf, off, *d)
            off += 72
        fout.seek(0)
        fout.write(header_buf)

    total_gb = os.path.getsize(output_path) / (1024 * 1024 * 1024)
    print(f"[ASFT] Done! {output_path}: {total_gb:.2f} GiB ({num_layers} layers, {len(toc_entries)} aux/dwd tensors) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert INT4 W4A8 SafeTensors into self-contained .asft v2 format")
    ap.add_argument("--input", required=True, help="Base INT4 W4A8 .safetensors")
    ap.add_argument("--adapter", default="", help="Optional pi-H3 DWD or AnyFlow2 adapter .safetensors")
    ap.add_argument("--output", required=True, help="Output self-contained .asft file")
    ap.add_argument("--max-layers", type=int, default=50, help="Number of DiT blocks (default: 50)")
    args = ap.parse_args()
    convert_to_asft(args.input, args.output, args.adapter, args.max_layers)


if __name__ == "__main__":
    main()
