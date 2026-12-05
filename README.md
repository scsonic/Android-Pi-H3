# Android Pi-H3 — On-Device Video + Audio Generation (MNN OpenCL)

Run **pi-H3 1.5** (`MiniMax-H3 FL2VA Pruned 20B` + `2-step pi-Flow v2` + `SolH3DWDHead` decoder-free pixel refiner + `Qwen3-VL-4B ClipProj v3.1`) **100% locally on Android smartphones** (with **iOS-ready clean INT4 weights**) using **Alibaba MNN OpenCL** with strict 1-layer streaming.

- **Pre-Converted MNN Models (INT8 & INT4 + Text Encoder + Sample 32B `.bin`s + Demo MP4s)**: [huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN)
- **Download Latest Android APK**: [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases)
- **MNN Layer-Streaming OpenCL Engine**: [github.com/scsonic/MNN (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)

---

## Features

- **All 3 Generation Modes**: `T2VA` (Text-to-Video+Audio), `I2VA` (Image-to-Video+Audio), `FL2VA` (First+Last Frame-to-Video+Audio).
- **Strict 1-Layer Streaming + Q-Tiled OpenCL FlashAttention**:
  - Splits all 50 DiT blocks into `qkv` + `ffn` shards and executes attention through a 1.2 KB weightless `attn_tile.mnn` OpenCL kernel, avoiding Adreno `CL_INVALID_BUFFER_SIZE` and fitting comfortably within 8 GB–16 GB mobile RAM (0 OOM across all benchmarks).
- **On-Device 24-Layer `Qwen3-VL-4B` + `ClipProj v3.1` Text Encoder**:
  - Replaces the 32B `Qwen3-VL-32B` text encoder with a unified 2.85 GB 24-layer unnormalized `Qwen3-VL-4B` + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3) v3.1 + Token-0 `sink_out` MNN model (**0.928–0.941 cosine similarity** against the official 32B NVFP4 text encoder), executed in CPU FP32 to prevent FP16 overflow on `sink_out`.
- **Full 456/456 `pi_h3_1_5_2step_dwd_adapter` Alignment**:
  - Includes all 46 merged LoRA blocks (with SwiGLU `[value; gate]` → `[gate; value]` half-swap), all 20 full-weight DWD overwrites on blocks 46–49, 2-layer `MiniMaxH3TokenRefiner`, official `*32` aspect-normalized 3D RoPE, and `SolH3DWDHead` with 3D Sol RoPE + `LayerNorm`.
- **MNN `W8A32` INT8 & Clean `Q8_0→INT4` Quantization**:
  - Unlike desktop CUDA `W8A8` (which requires Hadamard `ConvRot`), MNN OpenCL `Precision_High` runs **`W8A32`** (block-128 asymmetric INT8 weights + full FP32 activations). Clean `Q8_0`-sourced INT4 cuts storage in half (~10 GB vs ~20 GB) and runs **1.20x–1.40x faster** with nearly identical visual fidelity.
- **Jetpack Compose Material 3 Android App**:
  - Live compute-time & minimum-RAM estimator next to Submit, persistent FIFO Task Queue with stage/layer progress and MP4 playback, and SoC/GPU FP16 TFLOPS settings.

---

## Benchmarks & On-Device Demo Videos

**Test Device**: Snapdragon 8 Gen 2 (Adreno 740 OpenCL), 16 GB RAM, `pi-H3 1.5` 2-step DWD (`max_raw_t=1.0`, `final_step_size_scale=0.5`, `seed=42`). All 16 H.264 MP4s below were generated 100% on-device and are hosted directly in [`demos/`](demos/) (and mirrored on [Hugging Face `demos/`](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN/tree/main/demos)).

### 1. Five Dynamic-Scene Benchmark (`320×192`, 5.0s = 120 frames @ 24fps, 2-step)

| Scene | Description | INT8 Time (~20 GB) | INT4 Time (~10 GB) | Speedup | Demo MP4s |
|---|---|---:|---:|---:|---|
| `01_sports_basketball` | Sunset outdoor slam dunk, tracking shot | 698.6s (11.6m) | 590.8s (9.8m) | **1.18x** | [INT8](demos/int8/01_sports_basketball_int8.mp4) · [INT4](demos/int4/01_sports_basketball_int4.mp4) |
| `02_sports_surfing` | Surfer carving turquoise ocean wave | 691.0s (11.5m) | 576.3s (9.6m) | **1.20x** | [INT8](demos/int8/02_sports_surfing_int8.mp4) · [INT4](demos/int4/02_sports_surfing_int4.mp4) |
| `03_driving_mountain` | Red Ferrari on coastal cliff highway | 692.7s (11.5m) | 578.2s (9.6m) | **1.20x** | [INT8](demos/int8/03_driving_mountain_int8.mp4) · [INT4](demos/int4/03_driving_mountain_int4.mp4) |
| `04_nature_waterfall` | Multi-tiered rainforest waterfall mist | 698.0s (11.6m) | 580.1s (9.7m) | **1.20x** | [INT8](demos/int8/04_nature_waterfall_int8.mp4) · [INT4](demos/int4/04_nature_waterfall_int4.mp4) |
| `05_city_cyberpunk_rain` | Motorcyclist in neon-lit rainy Tokyo | 695.0s (11.6m) | 580.7s (9.7m) | **1.20x** | [INT8](demos/int8/05_city_cyberpunk_rain_int8.mp4) · [INT4](demos/int4/05_city_cyberpunk_rain_int4.mp4) |
| **5-Scene Average** | **320×192 (0.061 MP), 120 frames** | **695.1s (11.6m)** | **581.2s (9.7m)** | **1.20x** | [Raw Summary JSON](demos/benchmark_summary.json) |

### 2. Multi-Resolution Scaling (`03_driving_mountain`, 2.0s = 48 frames @ 24fps, 2-step)

| Preset | Resolution | Megapixels | Frames | INT8 Time | INT4 Time | Speedup | Demo MP4s |
|---|---|---:|---:|---:|---:|---:|---|
| `res_256x160_2s` | 256×160 | 0.041 MP | 48 (2.0s) | 340.0s (5.7m) | 243.3s (4.1m) | **1.40x** | [INT8](demos/int8/res_256x160_2s_int8.mp4) · [INT4](demos/int4/res_256x160_2s_int4.mp4) |
| `res_320x192_2s` | 320×192 | 0.061 MP | 48 (2.0s) | 399.5s (6.7m) | 293.4s (4.9m) | **1.36x** | [INT8](demos/int8/res_320x192_2s_int8.mp4) · [INT4](demos/int4/res_320x192_2s_int4.mp4) |
| `res_416x256_2s` | 416×256 | 0.106 MP | 48 (2.0s) | 527.0s (8.8m) | 413.6s (6.9m) | **1.27x** | [INT8](demos/int8/res_416x256_2s_int8.mp4) · [INT4](demos/int4/res_416x256_2s_int4.mp4) |

### 3. CC0 Image-to-Video (I2V) & High-Resolution Peak RAM Profiling (Live On-Device 4B Text Encoder + Clean INT4, 2.0s = 48 frames)

*All inputs below are verified **CC0 Public Domain** photos ([`demos/i2v_inputs/`](demos/i2v_inputs/)). Peak RAM was measured live every 2s via `/proc/<pid>/status` (`VmHWM`/`VmRSS`) + `/proc/meminfo` (`MemAvailable` delta capturing CPU + Adreno OpenCL GPU DRAM), and used to hardware-calibrate [`ComputeEstimator.kt`](android-app/app/src/main/kotlin/com/example/pih3video/estimator/ComputeEstimator.kt).*

| Case | Resolution (MP) | Video Tokens | INT4 Time | `text_encode` Peak | `dit_denoise` Peak | `dwd_decode` Peak | Measured Peak RAM | Calibrated Estimate | Demo MP4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `i2v_01_waterfall` | 320×192 (0.061) | 720 | 310.9s (5.2m) | 2.80 GB | 2.04 GB | 0.42 GB | **2.83 GB** | ≥ 3.00 GB | [MP4](demos/i2v/i2v_01_waterfall_320x192.mp4) |
| `i2v_02_mountain_lake` | 320×192 (0.061) | 720 | 303.9s (5.1m) | 2.63 GB | 2.03 GB | 0.47 GB | **2.84 GB** | ≥ 3.00 GB | [MP4](demos/i2v/i2v_02_mountain_lake_320x192.mp4) |
| `i2v_03_cat_portrait` | 320×192 (0.061) | 720 | 301.5s (5.0m) | 2.80 GB | 2.02 GB | 0.45 GB | **2.84 GB** | ≥ 3.00 GB | [MP4](demos/i2v/i2v_03_cat_portrait_320x192.mp4) |
| `hires_01_waterfall` | 512×320 (0.164) | 1,920 | 595.9s (9.9m) | 2.79 GB | 2.82 GB | 0.92 GB | **2.83 GB** | ≥ 3.00 GB | [MP4](demos/i2v/hires_01_waterfall_512x320.mp4) |
| `hires_02_mountain_lake` | 640×384 (0.246) | 2,880 | 844.5s (14.1m) | 2.80 GB | 2.40 GB | 1.01 GB | **2.83 GB** | ≥ 3.00 GB | [MP4](demos/i2v/hires_02_mountain_lake_640x384.mp4) |
| `hires_03_cat_portrait` | 768×448 (0.344) | 4,032 | 1271.4s (21.2m) | 2.75 GB | 2.29 GB | 1.27 GB | **2.83 GB** | ≥ 3.00 GB | [MP4](demos/i2v/hires_03_cat_portrait_768x448.mp4) |
| `hires_04_waterfall` | **832×480 (0.399)** | **4,680** | **1532.4s (25.5m)** | 2.84 GB | 2.44 GB | **2.23 GB** | **2.84 GB** | **≥ 3.00 GB** | [MP4](demos/i2v/hires_04_waterfall_832x480.mp4) |

---

## Quick Start

1. **Install the APK**: Download the latest APK from [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases).
2. **Download MNN Weights**: Fetch `common/`, `text_encoder/`, and either `int8/` (recommended for 12–16 GB RAM) or `int4/` (recommended for 8 GB RAM / iOS / faster speed) from [evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN).
3. **Push to Device**: Place all downloaded files directly into:
   ```text
   /sdcard/Android/data/com.example.pih3video/files/PiH3_MNN/
   ```
4. **Launch & Generate**: Open **Pi-H3 Video**, verify the model directory in **Settings**, enter a prompt in **Generate**, and track progress in **Tasks**.

---

## Building from Source (CI/CD)

Every push to `main` and every `v*` tag automatically compiles `scsonic/MNN` (`br-PiH3-android`) with Android NDK 27 and builds the Android APK via [`.github/workflows/android-release.yml`](.github/workflows/android-release.yml).

---

## Support & Multi-Device Testing Callout

We are actively optimizing on-device video+audio generation across mobile GPUs and NPUs (**Snapdragon 8 Elite / 8 Gen 3 / 8 Gen 2, MediaTek Dimensity 9400 / 9300, Exynos, and Apple Silicon iOS**).

**If you would like to support this open-source project** — by sponsoring cloud/quantization compute or providing access to additional Android / iOS smartphones for benchmarking, kernel tuning, and memory profiling — please open an Issue or reach out via GitHub! Every contribution directly helps bring faster, higher-resolution on-device video generation to more phones.

---

## License & Credits

- **Model Weights License**: The converted MiniMax-H3 / pi-H3 MNN weights hosted on Hugging Face are Model Derivatives governed by the official [**MiniMax H3 Community License Agreement**](LICENSE_MINIMAX_H3) (`minimax-h3-community-license-agreement`).
- **MiniMax-H3** (`MiniMaxAI/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`)
- **pi-H3 1.5** (`Lakonik/pi-H3`, `LakonLab`)
- **ClipProj-MiniMax-H3 v3.1** (`NicoLab28/ClipProj-MiniMax-H3`)
- **Alibaba MNN** (`alibaba/MNN`, extended at `scsonic/MNN`)
