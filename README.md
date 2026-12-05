# Android Pi-H3 — On-Device Video + Audio Generation (MNN OpenCL) `[Working Draft]`

> [!WARNING]
> **Work in Progress (Working Draft)**: This project is currently under active development and quality/accuracy verification (INT4 / INT8 quantization, I2VA/FL2VA conditioning, and mobile kernel optimization). Demo videos have been temporarily removed while new verified renders are being evaluated.

Run **pi-H3 1.5** (`MiniMax-H3 FL2VA Pruned 20B` + `2-step pi-Flow v2` + `SolH3DWDHead` decoder-free pixel refiner + `Qwen3-VL-4B ClipProj v3.1`) **100% locally on Android smartphones** (with **iOS-ready clean INT4 weights**) using **Alibaba MNN OpenCL** with strict 1-layer streaming.

- **Pre-Converted MNN Models (INT8 & INT4 + Text Encoder + Sample 32B `.bin`s)**: [huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN)
- **Download Latest Android APK**: [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases)
- **MNN Layer-Streaming OpenCL Engine**: [github.com/scsonic/MNN (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)

---

## Features

- **All 3 Generation Modes**: `T2VA` (Text-to-Video+Audio), `I2VA` (Image-to-Video+Audio), `FL2VA` (First+Last Frame-to-Video+Audio).
- **Strict 1-Layer Streaming + Q-Tiled OpenCL FlashAttention**:
  - Splits all 50 DiT blocks into `qkv` + `ffn` shards and executes attention through a 1.2 KB weightless `attn_tile.mnn` OpenCL kernel, avoiding Adreno `CL_INVALID_BUFFER_SIZE` and fitting within 8 GB–16 GB mobile RAM.
- **On-Device 24-Layer `Qwen3-VL-4B` + `ClipProj v3.1` Text Encoder**:
  - Replaces the 32B `Qwen3-VL-32B` text encoder with a unified 2.85 GB 24-layer unnormalized `Qwen3-VL-4B` + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3) v3.1 + Token-0 `sink_out` MNN model (**0.928–0.941 cosine similarity** against the official 32B NVFP4 text encoder), executed in CPU FP32 to prevent FP16 overflow on `sink_out`.
- **Full 456/456 `pi_h3_1_5_2step_dwd_adapter` Alignment**:
  - Includes all 46 merged LoRA blocks (with SwiGLU `[value; gate]` → `[gate; value]` half-swap), all 20 full-weight DWD overwrites on blocks 46–49, 2-layer `MiniMaxH3TokenRefiner`, official `*32` aspect-normalized 3D RoPE, and `SolH3DWDHead` with 3D Sol RoPE + `LayerNorm`.
- **Jetpack Compose Material 3 Android App**:
  - Hardware-calibrated compute-time & minimum-RAM estimator next to Submit, persistent FIFO Task Queue with stage/layer progress, and in-app H.264 MP4 muxing with automatic Gallery export (`Movies/PiH3Video/`).

---

## Preliminary Benchmarks (Snapdragon 8 Gen 2, 16 GB RAM, Adreno 740 OpenCL)

*Preliminary timing and peak-RAM measurements (`pi-H3 1.5` 2-step DWD, `W8A32` INT8 & clean `Q8_0→INT4`). New verified demo videos will be added after quality review.*

### 1. Five Dynamic-Scene Timing (`320×192`, 5.0s = 120 frames @ 24fps, 2-step)

| Scene | INT8 Time (~20 GB) | INT4 Time (~10 GB) | Speedup |
|---|---:|---:|---:|
| `01_sports_basketball` | 698.6s (11.6m) | 590.8s (9.8m) | **1.18x** |
| `02_sports_surfing` | 691.0s (11.5m) | 576.3s (9.6m) | **1.20x** |
| `03_driving_mountain` | 692.7s (11.5m) | 578.2s (9.6m) | **1.20x** |
| `04_nature_waterfall` | 698.0s (11.6m) | 580.1s (9.7m) | **1.20x** |
| `05_city_cyberpunk_rain` | 695.0s (11.6m) | 580.7s (9.7m) | **1.20x** |
| **5-Scene Average** | **695.1s (11.6m)** | **581.2s (9.7m)** | **1.20x** |

### 2. Resolution & Peak RAM Scaling (2.0s = 48 frames @ 24fps, 2-step, Live 4B Text Encoder + INT4)

| Resolution | Megapixels | Video Tokens | INT4 Time | Measured Peak RAM (CPU+GPU) |
|---|---:|---:|---:|---:|
| 256×160 | 0.041 MP | 480 | 243.3s (4.1m) | ~2.84 GB |
| 320×192 | 0.061 MP | 720 | 305.4s (5.1m) | 2.84 GB |
| 416×256 | 0.106 MP | 1,248 | 413.6s (6.9m) | ~2.84 GB |
| 512×320 | 0.164 MP | 1,920 | 595.9s (9.9m) | 2.83 GB |
| 640×384 | 0.246 MP | 2,880 | 844.5s (14.1m) | 2.83 GB |
| 768×448 | 0.344 MP | 4,032 | 1271.4s (21.2m) | 2.83 GB |
| 832×480 | 0.399 MP | 4,680 | 1532.4s (25.5m) | 2.84 GB |

---

## Quick Start

1. **Install the APK**: Download the latest APK from [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases).
2. **Download MNN Weights**: Fetch `common/`, `text_encoder/`, and either `int8/` (12–16 GB RAM) or `int4/` (8–16 GB RAM / iOS) from [evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN).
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
