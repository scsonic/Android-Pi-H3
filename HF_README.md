---
license: other
license_name: minimax-h3-community-license-agreement
license_link: LICENSE
base_model:
  - MiniMaxAI/MiniMax-H3
  - Lakonik/pi-H3
tags:
  - video-generation
  - text-to-video
  - image-to-video
  - mnn
  - android
  - ios
  - mobile
  - minimax-h3
  - pi-h3
  - opencl
  - int8
  - int4
---

# MiniMax-H3 / pi-H3 1.5 (2-Step DWD) — MNN Mobile Weights (INT8 & INT4)

Pre-converted **MNN** weights for running **pi-H3 1.5 (`MiniMax-H3 FL2VA Pruned 20B` + `2-Step pi-Flow v2` + `SolH3DWDHead` Decoder-Free Pixel Refiner)** directly on **Android (OpenCL)** and **iOS (Metal / CoreML)** with strict 1-layer streaming.

- **Android App, Converters & Live Demos**: [github.com/scsonic/Android-Pi-H3](https://github.com/scsonic/Android-Pi-H3)
- **Download Latest Android APK (GitHub Releases)**: [Android-Pi-H3 Releases](https://github.com/scsonic/Android-Pi-H3/releases)
- **MNN Layer-Streaming OpenCL Engine**: [github.com/scsonic/MNN (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)

---

## Repository Structure

| Folder | Contents | Size | Target Device |
|---|---|---:|---|
| `common/` | `dit_in_proj.mnn`, `video_vae_encoder.mnn`, `attn_tile.mnn`, `adaln_t_table.bin`, `tokenizer.txt` | ~340 MB | Required for all |
| `text_encoder/` | `qwen3_vl_4b_clipproj_v31_int4.mnn` (+ `.weight`) — exact 24-layer unnormalized `Qwen3-VL-4B` + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3) v3.1 + Token-0 `sink_out` (**0.928–0.941 cosine** vs official 32B NVFP4) | 2.85 GB | Android & iOS |
| `int8/` | 50 split `dit_block_XX_{qkv,ffn}_int8.mnn` (converted from `Q8_0` with full-weight blocks 46–49 DWD overwrites & SwiGLU LoRA alignment) + `token_refiner_int8.mnn` + `dwd_refiner_int8.mnn` (Sol 3D RoPE + LayerNorm) + `dit_out_proj_int8.mnn` | ~20.0 GB | Android 12GB / 16GB RAM |
| `int4/` | 50 split clean `Q8_0`-sourced `dit_block_XX_{qkv,ffn}_int4.mnn` + `token_refiner_int4.mnn` + `dwd_refiner_int4.mnn` + `dit_out_proj_int4.mnn` | ~10.0 GB | iOS & 8GB–16GB Android (**1.20x–1.40x faster**) |
| `sample_32b_text_bins/` | 5 precomputed official 32B NVFP4 50th-layer unnormalized `text_embeds_32b_*.bin` files + `metadata_32b.json` | ~11 MB | Fast DiT/DWD benchmarking |
| `demos/` | 16 on-device generated H.264 MP4 benchmark demos (`demos/int8/` & `demos/int4/`) + `benchmark_table.md` | ~4.8 MB | Preview |

---

## On-Device Benchmarks (Snapdragon 8 Gen 2, 16 GB RAM, Adreno 740 OpenCL)

### 1. Five Dynamic-Scene Benchmark (`320×192`, 5.0s = 120 frames @ 24fps, 2-step)

| Scene | INT8 Time (~20 GB) | INT4 Time (~10 GB) | Speedup | Demo MP4s |
|---|---:|---:|---:|---|
| `01_sports_basketball` | 698.6s (11.6m) | 590.8s (9.8m) | **1.18x** | [INT8](demos/int8/01_sports_basketball_int8.mp4) · [INT4](demos/int4/01_sports_basketball_int4.mp4) |
| `02_sports_surfing` | 691.0s (11.5m) | 576.3s (9.6m) | **1.20x** | [INT8](demos/int8/02_sports_surfing_int8.mp4) · [INT4](demos/int4/02_sports_surfing_int4.mp4) |
| `03_driving_mountain` | 692.7s (11.5m) | 578.2s (9.6m) | **1.20x** | [INT8](demos/int8/03_driving_mountain_int8.mp4) · [INT4](demos/int4/03_driving_mountain_int4.mp4) |
| `04_nature_waterfall` | 698.0s (11.6m) | 580.1s (9.7m) | **1.20x** | [INT8](demos/int8/04_nature_waterfall_int8.mp4) · [INT4](demos/int4/04_nature_waterfall_int4.mp4) |
| `05_city_cyberpunk_rain` | 695.0s (11.6m) | 580.7s (9.7m) | **1.20x** | [INT8](demos/int8/05_city_cyberpunk_rain_int8.mp4) · [INT4](demos/int4/05_city_cyberpunk_rain_int4.mp4) |
| **5-Scene Average** | **695.1s (11.6m)** | **581.2s (9.7m)** | **1.20x** | [Benchmark Table](demos/benchmark_table.md) |

### 2. Multi-Resolution Scaling (`03_driving_mountain`, 2.0s = 48 frames @ 24fps, 2-step)

| Preset | Resolution | Megapixels | Frames | INT8 Time | INT4 Time | Speedup | Demo MP4s |
|---|---|---:|---:|---:|---:|---:|---|
| `res_256x160_2s` | 256×160 | 0.041 MP | 48 (2.0s) | 340.0s (5.7m) | 243.3s (4.1m) | **1.40x** | [INT8](demos/int8/res_256x160_2s_int8.mp4) · [INT4](demos/int4/res_256x160_2s_int4.mp4) |
| `res_320x192_2s` | 320×192 | 0.061 MP | 48 (2.0s) | 399.5s (6.7m) | 293.4s (4.9m) | **1.36x** | [INT8](demos/int8/res_320x192_2s_int8.mp4) · [INT4](demos/int4/res_320x192_2s_int4.mp4) |
| `res_416x256_2s` | 416×256 | 0.106 MP | 48 (2.0s) | 527.0s (8.8m) | 413.6s (6.9m) | **1.27x** | [INT8](demos/int8/res_416x256_2s_int8.mp4) · [INT4](demos/int4/res_416x256_2s_int4.mp4) |

### 3. CC0 Image-to-Video (I2V) & High-Resolution Peak RAM Profiling (Live 4B Text Encoder + INT4, 2.0s = 48 frames)

| Case | Resolution (MP) | Video Tokens | INT4 Time | Measured Peak RAM | `dwd_decode` Peak | Demo MP4 |
|---|---|---:|---:|---:|---:|---|
| `i2v_01_waterfall` | 320×192 (0.061) | 720 | 310.9s (5.2m) | **2.83 GB** | 0.42 GB | [MP4](demos/i2v/i2v_01_waterfall_320x192.mp4) |
| `i2v_02_mountain_lake` | 320×192 (0.061) | 720 | 303.9s (5.1m) | **2.84 GB** | 0.47 GB | [MP4](demos/i2v/i2v_02_mountain_lake_320x192.mp4) |
| `i2v_03_cat_portrait` | 320×192 (0.061) | 720 | 301.5s (5.0m) | **2.84 GB** | 0.45 GB | [MP4](demos/i2v/i2v_03_cat_portrait_320x192.mp4) |
| `hires_01_waterfall` | 512×320 (0.164) | 1,920 | 595.9s (9.9m) | **2.83 GB** | 0.92 GB | [MP4](demos/i2v/hires_01_waterfall_512x320.mp4) |
| `hires_02_mountain_lake` | 640×384 (0.246) | 2,880 | 844.5s (14.1m) | **2.83 GB** | 1.01 GB | [MP4](demos/i2v/hires_02_mountain_lake_640x384.mp4) |
| `hires_03_cat_portrait` | 768×448 (0.344) | 4,032 | 1271.4s (21.2m) | **2.83 GB** | 1.27 GB | [MP4](demos/i2v/hires_03_cat_portrait_768x448.mp4) |
| `hires_04_waterfall` | **832×480 (0.399)** | **4,680** | **1532.4s (25.5m)** | **2.84 GB** | **2.23 GB** | [MP4](demos/i2v/hires_04_waterfall_832x480.mp4) |

---

## Key Technical Highlights

1. **Strict 1-Layer Streaming + Q-Tiled OpenCL FlashAttention**:
   - Each DiT block is split into `qkv` + `ffn` and executed with a 1.2 KB weightless `attn_tile.mnn` kernel (`Bq=256/64`), preventing Adreno `CL_INVALID_BUFFER_SIZE` and keeping peak memory within mobile limits.
2. **MNN `W8A32` Precision (No `ConvRot` Required)**:
   - Unlike desktop CUDA `W8A8` (which needs Hadamard `ConvRot` to tame INT8 activation outliers), MNN OpenCL `Precision_High` keeps **all activations in full FP32** with block-128 asymmetric INT8 weights.
3. **Full 456/456 `pi_h3_1_5_2step_dwd_adapter` Alignment**:
   - Properly merges all 46 LoRA blocks (with `diffusers` `[value; gate]` → GGUF `[gate; value]` SwiGLU half-swap) AND applies all 20 full-weight DWD overwrites on blocks 46–49 (`attn.to_out.0`, `ff.net.0.proj`, `ff.net.2`, `adaln_proj.linear.bias`).
4. **Drop-in 24-Layer `Qwen3-VL-4B` + `ClipProj v3.1` Text Encoder**:
   - Runs in CPU FP32 (~2–3s per prompt) to avoid FP16 overflow on the `sink_out` (~16,366 norm) token, matching the official 32B NVFP4 text encoder at **0.928–0.941 cosine similarity**.

---

## Quick Setup on Android

Place the downloaded files into:
```text
/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN/
```
Copy all files from `common/`, `text_encoder/`, and either `int8/` (12–16 GB RAM) or `int4/` (8–16 GB RAM / faster) directly into that folder, then install the APK from [Android-Pi-H3 Releases](https://github.com/scsonic/Android-Pi-H3/releases).

---

## Support & Multi-Device Testing

We are looking for community support and additional Android / iOS devices (**Snapdragon 8 Elite / 8 Gen 3, Dimensity 9400 / 9300, Exynos, Apple Silicon**) to expand mobile video generation benchmarks and kernel optimizations. Please reach out on [GitHub (`scsonic/Android-Pi-H3`)](https://github.com/scsonic/Android-Pi-H3/issues)!

---

## License & Credits

- **License**: These converted model weights are Model Derivatives of **MiniMax-H3** and are distributed under the official [**MiniMax H3 Community License Agreement**](LICENSE) (`minimax-h3-community-license-agreement`). Please review [LICENSE](LICENSE) before downloading or using the weights.
- Base model: **MiniMax-H3** (`MiniMaxAI/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`)
- 2-step distillation & DWD refiner: **pi-H3 1.5** (`Lakonik/pi-H3`, `LakonLab`)
- 4B Text Encoder projection: **ClipProj-MiniMax-H3 v3.1** (`NicoLab28/ClipProj-MiniMax-H3`)
- Mobile inference engine: **Alibaba MNN** (extended at `scsonic/MNN` `br-PiH3-android`)
