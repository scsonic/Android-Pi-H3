# Android-Tela

**On-Device MiniMax-H3 / pi-H3 1.5 / Ref2VA Video Generation Engine for Android (Snapdragon / ARM64)**

`android-tela` is a bare-metal C++20 & Kotlin Android video generation engine inspired by and format-compatible with **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**. It ports Tela's quantized **W4A8** streaming DiT architecture, sparse/quantized attention kernels, step-caching planners, and on-device **SolH3DWDHead** pixel refiner from CUDA to **ARM64 NEON (`i8mm` / `SDOT` / `FP16`) + Qualcomm Adreno OpenCL**, enabling photorealistic `1376×768` video generation directly on flagship Android smartphones without cloud servers or a separate 4.8 GB Video VAE.

> **Credits & Upstream Reference**: All model formats, quantization layouts, adapter overlay rules, attention heuristics, and DWD head mathematics follow **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**. No re-uploaded or converted weights are required — `android-tela` loads official Tela & Lakonik `.safetensors` checkpoints directly.

---

## Key Features & Tela-Compatible Algorithms

| Subsystem | Upstream Tela Concept | Android-Tela Mobile Implementation |
| :--- | :--- | :--- |
| **Weight Format** | Pre-quantized W4A8 `.safetensors` (SVDQuant `rank=32`, `group_size=256`, SmoothQuant scales) | Zero-copy `mmap` loader (`safetensors.cpp`), directly loads official `sfumato-ai/MiniMax-H3-INT4` checkpoints |
| **Linear GEMM & Fused SwiGLU** | W4A8 GEMM + SVDQuant low-rank branch + fused Dual-SwiGLU | **ARM64 NEON `i8mm` (`vmmlaq_s32`) / `SDOT` (`vdotq_s32`)**, **Qualcomm Adreno OpenCL** (`w4a8_opencl.cpp`), and **Hybrid CPU+GPU** concurrent row-split (`HybridHetero`) |
| **Memory Streaming** | Per-block weight streaming without holding the 33B DiT in RAM | Double-buffered **`RingFeeder`** (`madvise(MADV_WILLNEED)` prefetch + `MADV_DONTNEED` evict) + 2048-token chunked QKV / OutProj / FFN (`~5.6 GB` peak RAM even at `1376×768` 5s) |
| **Attention Accelerators** | FlashAttention-2, SageAttention INT8 (Smooth-K), Spark Sparse Attention + Sparge PV-Skip | `attn_neon.cpp` (ARM64 `SDOT` online-softmax Flash2/Sage INT8 + Tela-aligned Spark `min_rows=12288` & Step-0 dense warmup) + `attn_opencl.cpp` |
| **Step Caching & Token Pruning** | TeaCache, TaylorSeer (5+ steps), CodecOPSD / PCRG reference token pruning | `cache_plan.cpp` & `codecopsd.cpp` matching Tela's `plan/make.cpp` thresholds |
| **Adapters & Full Overlays** | `:branch` LoRA + Diffusers `[up, gate]` swap + Blocks 46–49 full FP16 overlays + AnyFlow 2.0 Horizon Basis | Full support for **pi-H3 1.5 (2-step & 4-step DWD)** and **AnyFlow 2.0 Ref2VA (4-step)** with 4-row NEON FP16 tiling |
| **On-Device RGB Decoding** | `SolH3DWDHead` (8-block shifted `5×16×16` windowed attention + 24-pair 3D RoPE + SwiGLU) | Pure C++20 + ARM64 NEON `dwd_decoder.cpp` with 256-row chunked FFN — decodes RGB frames directly on-device with **zero Video VAE** |

---

## Supported Official Weights (No Custom Hugging Face Mirror Required)

`android-tela` reads the exact `.safetensors` files referenced by **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** directly from their official Hugging Face repositories:

| Role | Official Hugging Face Repository | File | Size |
| :--- | :--- | :--- | :--- |
| **FL2VA / pi-H3 Base DiT (W4A8)** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) | `dit/minimax-h3-fl2va-int4.safetensors` | ~11.0 GB |
| **Ref2VA Base DiT (W4A8)** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) | `dit/minimax-h3-ref2va-int4.safetensors` | ~11.0 GB |
| **pi-H3 1.5 2-Step DWD Adapter** | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) | `pi_h3_1_5_2step_dwd_adapter/diffusion_pytorch_model.safetensors` | ~3.5 GB |
| **pi-H3 1.5 4-Step DWD Adapter** | [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) | `pi_h3_1_5_4step_dwd_adapter/diffusion_pytorch_model.safetensors` | ~3.5 GB |
| **AnyFlow 2.0 Ref2VA 4-Step LoRA** | [`sfumato-ai/AnyFlow2-H3-safetensors`](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors) | `anyflow2_h3_ref2va_33b_4step_bf16.safetensors` | ~2.65 GB |

Place the downloaded `.safetensors` files in `/sdcard/pih3_models/` on your Android device (or use the built-in resumable downloader in the Android App's Settings screen).

---

## Repository Structure

```text
android-tela/
├── native-engine/          # Pure C++20 engine (ARM64 NEON i8mm/SDOT + Adreno OpenCL)
│   ├── include/pih3/       # Headers: w4a8, attention, cache_plan, codecopsd, ring_feeder, h3_model, dwd_decoder
│   ├── src/
│   │   ├── kernels/        # w4a8_neon.cpp, w4a8_opencl.cpp, attn_neon.cpp, attn_opencl.cpp
│   │   ├── runtime/        # safetensors.cpp, ring_feeder.cpp, cache_plan.cpp, codecopsd.cpp, thread_pool.cpp, opencl_runtime.cpp
│   │   └── models/         # h3_dit.cpp (50-layer streaming DiT + LoRA/Overlay), dwd_decoder.cpp (SolH3DWDHead)
│   └── apps/pih3_cli.cpp   # Standalone Android ARM64 CLI for headless benchmarking & batch rendering
├── android-app/            # Jetpack Compose Android App (JNI -> libpih3_jni.so -> native-engine)
└── converter/              # Helper scripts (precomputed text embeddings & optional VAE verification)
```

---

## Build & Run

### 1. Build Standalone Android ARM64 CLI (`pih3_cli`)

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
cmake -S native-engine -B native-engine/build_android_arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-30 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build native-engine/build_android_arm64 --target pih3_cli -j8
```

Push and run on a Snapdragon 8 Gen 2 / QCS8550 (16 GB RAM) device:

```bash
adb push native-engine/build_android_arm64/pih3_cli /data/local/tmp/pih3_cli
adb shell chmod +x /data/local/tmp/pih3_cli

adb shell "/data/local/tmp/pih3_cli \
  --checkpoint /sdcard/pih3_models/minimax-h3-fl2va-int4.safetensors \
  --adapter /sdcard/pih3_models/pi_h3_1_5_2step_dwd_adapter.safetensors \
  --dwd /sdcard/pih3_models/pi_h3_1_5_2step_dwd_adapter.safetensors \
  --text-bin /data/local/tmp/text_03_driving.bin \
  --size 1376x768 --frames 22 --steps 2 \
  --backend hybrid --attn spark+sage \
  --out-dir /data/local/tmp/out_frames"
```

### 2. Build Android App (APK)

```bash
cd android-app
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

---

## On-Device Benchmarks & Demo Videos (Qualcomm Snapdragon 8 Gen 2 / QCS8550, 16 GB RAM)

🎬 **[Watch All Timed On-Device Demo Videos on GitHub Pages → https://scsonic.github.io/android-tela/](https://scsonic.github.io/android-tela/)**

| Demo / Model | Resolution | Frames | Steps | Backend & Attention | Decoder | Elapsed Time |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| `pi-H3 1.5` Coastal Ferrari | `512×320` | 22 | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **19m 18s** |
| `pi-H3 1.5` Waterfall / Basketball / Cyberpunk / Car | `1376×768` | 22 | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **1h 36m 18s – 1h 38m 45s** |
| `pi-H3 1.5` Surfing (Landscape 5s) | `960×544` | 124 (5s) | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **5h 20m 32s** (19,232s) |
| `pi-H3 1.5` Basketball Dunk (Portrait 5s) | `544×960` | 124 (5s) | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **5h 20m 12s** (19,212s) |
| `pi-H3 1.5` Cyberpunk Rain Chase (Portrait 5s) | `544×960` | 124 (5s) | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **5h 19m 10s** (19,150s) |
| `pi-H3 1.5` Coastal Ferrari (HD 5s) | `1376×768` | 124 (5s) | 2 | Hybrid NEON `i8mm` + Adreno OpenCL (`spark+sage`) | On-Device `SolH3DWDHead` | **16h 30m 26s** (59,426s) |
| `AnyFlow 2.0` (Ref2VA Miku) | `384×512` | 22 | 4 | Hybrid NEON `i8mm` + Adreno OpenCL | Video VAE | Verified (`< 550 MB` DiT RAM) |

---

## Acknowledgements

- **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** — Reference W4A8 quantization layout, Spark/Sage/Flash attention architecture, TeaCache/TaylorSeer/CodecOPSD planners, and `SolH3DWDHead` specification.
- **[MiniMax-H3](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)** & **[Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3)** — Base video diffusion model and 2/4-step DWD distillation adapters.
