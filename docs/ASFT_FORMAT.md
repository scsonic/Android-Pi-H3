---
license: apache-2.0
tags:
  - android
  - mobile-ai
  - minimax-h3
  - qwen-image
  - vulkan
  - opencl
  - qnn
  - npu
  - quantization
  - w4a8
  - layer-streaming
---

# ASFT — Android-Optimized Streaming Format for Tensors (`.asft`)

> **ASFT** is an Android-optimized tensor container inspired by SafeTensors, featuring **4KB-aligned storage**, **layer-by-layer streaming**, **pre-transposed SoA layouts**, and **heterogeneous CPU/GPU/NPU inference** from a single file.

---

## Why ASFT? (Why SafeTensors & GGUF Fall Short on Android)

Running frontier 15B–33B generative models like **MiniMax-H3 (33B Video DiT)** or **Qwen-Image 2.1** on an Android smartphone faces two hard physical walls:
1. **Strict Mobile RAM Budget**: A 14.5 GB INT4 model cannot stay resident in Android RAM without triggering LMKD (Low Memory Killer). It **must stream layer-by-layer** from UFS storage and immediately evict finished layers (`MADV_DONTNEED` / `posix_fadvise`) so peak RSS stays constant (`~2 layers + activations`).
2. **Heterogeneous Mobile SoC Memory Access**: Mobile GPUs (Adreno / Mali) and NPUs (Qualcomm Hexagon HTP) suffer 3×–10× slowdowns on row-major `[N, K]` weights or AoS block-interleaved formats (`GGUF Q4_K`) due to uncoalesced reads and runtime header decoding.

| Feature | `.safetensors` | `.gguf` | **`.asft` (ASFT v2)** |
| :--- | :---: | :---: | :---: |
| File size vs INT4 SafeTensors | 1.0× | ~1.0× | **~1.0× (zero weight bloat)** |
| 4KB Page-Aligned Per-Layer Blobs | No (scattered tensors) | No (monolithic) | **Yes (constant-stride 4KB streaming)** |
| Peak RAM on 33B Models | Full model (OOM) | Full/partial mmap | **~2 layers + activations (never OOMs)** |
| Pre-Transposed SoA `[K/32, N]` | No (row-major `[N, K]`) | No (AoS `Q4_K` blocks) | **Yes (128-bit GPU coalesced loads)** |
| Offset-Binary `+8` Nibbles | No (signed unpack) | Complex sub-scales | **Yes (1-instruction GPU/NEON unpack)** |
| Header Parsing Overhead | JSON parse | Variable KV metadata | **Zero (fixed 4KB C struct + binary TOC)** |
| **Single File for CPU + OpenCL + Vulkan + NPU** | No | CPU/GPU only | **Yes (ARM64 SDOT + OpenCL + Vulkan 1.3 + QNN HTP)** |

---

## Key Architectural Highlights

1. **Three-Section 4KB Page-Aligned Container**:
   - **Header (`4 KB`, offset 0)**: Fixed C struct (`ASFT0002` magic, dimensions, `layers_offset`, constant `layer_stride`, linear descriptors, `toc_offset`). Zero JSON parsing.
   - **Per-Layer Self-Contained Contiguous Blobs**: Every DiT block's `qkv_proj`, `out_proj`, `mlp.fc1`, `mlp.fc2` (weights, group scales, SmoothQuant scales, SVDQuant rank-32 `lora_down` & transposed `lora_up`) packed into a single 4KB-aligned sequential blob. Streamed with `MADV_SEQUENTIAL` at full UFS bandwidth (`~892 MB/s`) and evicted right after execution.
   - **Auxiliary & Decoder Section + Binary TOC**: Global embeddings, AdaLN, Norms, LoRA adapters, and embedded `SolH3DWDHead` RGB decoder packed into the same `.asft` file — **one single file runs end-to-end video generation with zero external `.safetensors` at runtime**.

2. **Pre-Transposed Coalesced SoA Layout (Unified Across 4 Backends)**:
   - `q_packed`: `uint4[K/32, N]` (16 bytes = 32 4-bit weights per `[kb, n]`, pre-shifted by `+8` into `[0..15]`)
   - `w_scale`: `half[K/256, N]` (FP16 per-group scales)
   - `lora_up`: `half[32, N]` (pre-transposed for contiguous NEON FP16 SAXPY)
   - **One `.asft` file directly feeds**:
     - **ARM64 CPU**: `vdotq_s32` (`SDOT`) / `i8mm`
     - **Adreno OpenCL**: 4×4 register-tiled FP16 `mad()` (`439 GFLOPS`)
     - **Adreno Vulkan 1.3**: Hardware INT8 `OpSDotAccSat` (`dp4a`) (`443 GFLOPS`)
     - **Qualcomm Hexagon V73 NPU (QNN HTP)**: 4 reusable `TileM=512` N-tiled HMX graphs (`3.2 MB` cache) fed via fast multi-threaded 16-entry LUT unpack (`4.41 TOPS`, `cos = 0.999802` vs FP32)!

---

## Verified Qualcomm QCS8550 (Snapdragon 8 Gen 2) Benchmarks

End-to-end **MiniMax-H3 / pi-H3 1.5 (33B, 50 layers, 2-step DWD)** `1376×768` 22-frame video generation on a single Android device:

| Format & Runtime | Per-Layer DiT Time (Blocks 1–46) | Full `1376×768` 22f Total | Speedup |
| :--- | :---: | :---: | :---: |
| INT4 `.safetensors` (CPU/OpenCL baseline) | `58.2 s / layer` | `1h 36m 58s` | `1.00×` |
| **`.asft`** — OpenCL W4A16 (680 MHz) | `39.0 s / layer` | `1h 05m 05s` | `1.49×` |
| **`.asft`** — Hybrid Vulkan 1.3 W4A8 + ARM64 SDOT | `28.3 s / layer` | `1h 00m 56s` | `1.59×` |
| **`.asft`** — **Tri-Engine (Hexagon V73 NPU + Vulkan W4A8 + ARM64 SDOT, 10% CPU headroom)** | **`15.5 s / layer`** | **`41m 19s`** | **`2.35×`** |

*(At `512×320` 22 frames, Tri-Engine `.asft` runs at **`1.85–2.38 s/layer`** and finishes the entire 2-step 50-layer video + RGB decode in **`6m 25s`**.)*

---

## Repository Layout

- `minimax-h3-int4/` — Ready-to-run INT4 MiniMax-H3 `.asft` models for Android (`pi-H3 1.5 2-step DWD`, `4-step DWD`, `Ref2VA 4-step AnyFlow2`)
- `text-encoder-4b-clipproj-v31/` — Lightweight `2.7 GB` **Qwen3-VL-4B + ClipProj v3.1** (`4B → 32B 5120-dim` single-shot text encoder, replaces the 67 GB 32B text encoder with verified cinema-grade fidelity!)
- `converter/convert_to_asft.py` — Standalone Python converter from INT4 W4A8 SafeTensors → `.asft` v2
- `converter/encode_prompt_4b_clipproj.py` — Single-shot CLI to encode any prompt into MiniMax-H3 `[L, 5120]` `.bin` embeddings in ~14s using `text-encoder-4b-clipproj-v31/`

### Usage (Convert Your Own Model)

```bash
python3 converter/convert_to_asft.py \
  --input minimax-h3-fl2va-int4.safetensors \
  --adapter pi_h3_1_5_2step_dwd_adapter.safetensors \
  --output minimax-h3-pih3-2step-dwd.asft
```

Runtime engine & Android app: [scsonic/android-tela](https://github.com/scsonic/android-tela)
