# Android Pi-H3 — On-Device Video + Audio Generation (MNN OpenCL)

Run **pi-H3 1.5** (`MiniMax-H3 FL2VA Pruned 20B` + `2-step pi-Flow v2` + `SolH3DWDHead` decoder-free pixel refiner + `Qwen3-VL-4B ClipProj v3.1`) **100% locally on Android smartphones** (and iOS-ready INT4 weights) using **Alibaba MNN OpenCL** with strict 1-layer streaming.

- **Pre-Converted MNN Models (INT8 & INT4 + Text Encoder + Demo MP4s)**: [huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN)
- **Download Latest Android APK**: [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases)
- **MNN Layer-Streaming OpenCL Engine**: [github.com/scsonic/MNN (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)

---

## Features

- **All 3 Generation Modes**: `T2VA` (Text-to-Video+Audio), `I2VA` (Image-to-Video+Audio), `FL2VA` (First+Last Frame-to-Video+Audio).
- **Strict 1-Layer Streaming + Q-Tiled OpenCL FlashAttention**:
  - Splits all 50 DiT blocks into `qkv` + `ffn` shards and executes attention through a 1.2 KB weightless `attn_tile.mnn` OpenCL kernel, avoiding Adreno `CL_INVALID_BUFFER_SIZE` and fitting comfortably within 8 GB–16 GB mobile RAM.
- **On-Device 24-Layer `Qwen3-VL-4B` + `ClipProj v3.1` Text Encoder**:
  - Replaces the 32B `Qwen3-VL-32B` text encoder with a unified 2.85 GB 24-layer unnormalized `Qwen3-VL-4B` + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3) v3.1 + Token-0 `sink_out` MNN model (**0.928–0.941 cosine similarity** against the official 32B NVFP4 text encoder).
- **Full 456/456 `pi_h3_1_5_2step_dwd_adapter` Alignment**:
  - Includes all 46 merged LoRA blocks (with SwiGLU `[value; gate]` → `[gate; value]` half-swap), all 20 full-weight DWD overwrites on blocks 46–49, 2-layer `MiniMaxH3TokenRefiner`, official `*32` aspect-normalized 3D RoPE, and `SolH3DWDHead` with 3D Sol RoPE + `LayerNorm`.
- **Jetpack Compose Material 3 Android App**:
  - Live compute-time & minimum-RAM estimator next to Submit, persistent FIFO Task Queue with stage/layer progress and MP4 playback, and SoC/GPU FP16 TFLOPS settings.

---

## Benchmarks (Snapdragon 8 Gen 2, 16 GB RAM, Adreno 740 OpenCL)

*Benchmarks use 2-step `pi-H3 1.5 DWD` (`max_raw_t=1.0`, `final_step_size_scale=0.5`) with full `W8A32` (INT8 weights + FP32 activations) and clean `Q8_0`-sourced INT4 weights.*

> Live INT8 vs INT4 timing tables and H.264 demo MP4s are currently running on-device and will be updated automatically upon completion. See [`release_benchmarks/benchmark_table.md`](release_benchmarks/benchmark_table.md) and the [Hugging Face `demos/` folder](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN/tree/main/demos).

---

## Quick Start

1. **Install the APK**: Download `app-debug.apk` (or release APK) from [GitHub Releases](https://github.com/scsonic/Android-Pi-H3/releases).
2. **Download MNN Weights**: Fetch `common/`, `text_encoder/`, and either `int8/` (recommended for 12–16 GB RAM) or `int4/` (for 8 GB RAM / iOS) from [evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN](https://huggingface.co/evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN).
3. **Push to Device**: Place all downloaded files into:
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

**If you would like to support this open-source project** — by sponsoring cloud/quantization compute or providing access to additional Android / iOS devices for benchmarking and kernel tuning — please open an Issue or reach out via GitHub! Every contribution directly helps bring faster, higher-resolution on-device video generation to more phones.

---

## Credits

- **MiniMax-H3** (`MiniMaxAI/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`)
- **pi-H3 1.5** (`Lakonik/pi-H3`, `LakonLab`)
- **ClipProj-MiniMax-H3 v3.1** (`NicoLab28/ClipProj-MiniMax-H3`)
- **Alibaba MNN** (`alibaba/MNN`, extended at `scsonic/MNN`)
