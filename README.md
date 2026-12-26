# Android-Tela

**On-Device MiniMax-H3 / pi-H3 1.5 / Ref2VA Video Generation App & Engine for Android (Snapdragon / ARM64)**

🎬 **[Live Demo Videos (GitHub Pages)](https://scsonic.github.io/android-tela/)** &nbsp;•&nbsp; 📦 **[Download Latest Release APK](https://github.com/scsonic/android-tela/releases/latest)** &nbsp;•&nbsp; 🤗 **[ASFT Models (evankuo/ASFT)](https://huggingface.co/evankuo/ASFT)** &nbsp;•&nbsp; 🔗 **[Upstream: sfumato-ai/tela](https://github.com/sfumato-ai/tela)**

`android-tela` is a bare-metal C++20 & Kotlin Android video generation engine powered by the **[ASFT (Android SafeTensors, `.asft`)](docs/ASFT_FORMAT.md)** streaming container and a **Tri-Engine Heterogeneous W4A8 Scheduler (`Qualcomm Hexagon V73 NPU + Adreno 740 Vulkan 1.3 W4A8 dp4a + ARM64 SDOT/i8mm`)**, inspired by **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**. It streams 33B MiniMax-H3 / pi-H3 1.5 layers on-device with fixed low RAM and decodes RGB via pure-C++ **SolH3DWDHead** without cloud servers or a separate 4.8 GB Video VAE.

> **ASFT Format (`.asft`)**: *ASFT is an Android-optimized tensor container inspired by SafeTensors, featuring 4KB-aligned storage, layer-by-layer streaming, pre-transposed SoA layouts, and heterogeneous CPU/GPU/NPU inference.* Ready-to-run INT4 MiniMax-H3 `.asft` weights can be downloaded directly inside the app from **[`evankuo/ASFT`](https://huggingface.co/evankuo/ASFT)**, or converted offline with `converter/convert_to_asft.py`.

---

## Quick Start (Install Release APK)

1. **Download & Install the APK**:
   Grab the latest pre-built ARM64 Release APK from **[GitHub Releases](https://github.com/scsonic/android-tela/releases/latest)** (`AndroidTela-*-arm64-v8a-release.apk`) and install it on your Snapdragon Android phone (12–16 GB RAM recommended).
2. **Download `.asft` Model Directly in the App (or via `adb`)**:
   Open **Settings → Download ASFT Models** to download ready-to-run self-contained `.asft` checkpoints directly from **[`huggingface.co/evankuo/ASFT`](https://huggingface.co/evankuo/ASFT/tree/main/minimax-h3-int4)** (resumable), or convert your own INT4 SafeTensors with:
   ```bash
   python3 converter/convert_to_asft.py \
     --input minimax-h3-fl2va-int4.safetensors \
     --adapter pi_h3_1_5_2step_dwd_adapter.safetensors \
     --output minimax-h3-pih3-2step-dwd.asft
   adb push minimax-h3-pih3-2step-dwd.asft /sdcard/pih3_models/
   ```
   One single `.asft` file (`~14.5 GiB`) embeds all 50 pre-transposed SoA W4A8 DiT blocks, SVDQuant LoRAs, Blocks 46–49 FP16 Overlays, and `SolH3DWDHead` — and directly feeds **CPU, OpenCL, Vulkan 1.3, and Hexagon NPU** with zero re-conversion!
3. **Generate**:
   Choose resolution (`512×320`, `960×544`, `544×960`, `1376×768`), duration (`22` frames or `124` frames / 5s), and backend (`Hybrid` Tri-Engine NPU+Vulkan+CPU, automatically falling back to Vulkan+CPU when NPU is absent).

*(For developers who want headless `adb` benchmarking or CLI batch rendering, see [docs/CLI_GUIDE.md](docs/CLI_GUIDE.md).)*

---

## App Screenshots

| Generation & Prompt Enhancer | Tela W4A8 Engine & Accelerators | Model Streaming & Official HF Downloader |
| :---: | :---: | :---: |
| <img src="docs/screenshots/01_generate.png" width="260" alt="Generate screen" /> | <img src="docs/screenshots/03_settings.png" width="260" alt="Tela W4A8 engine settings" /> | <img src="docs/screenshots/04_settings_models.png" width="260" alt="Model weights and downloader" /> |

---

## Key Features & Tela-Compatible Algorithms

| Subsystem | Upstream Tela Concept | Android-Tela Mobile Implementation |
| :--- | :--- | :--- |
| **Weight Format (`.asft` v2)** | Pre-quantized W4A8 `.safetensors` (SVDQuant `rank=32`, `group_size=256`, 256-pt Hadamard, SmoothQuant) | **4KB Page-Aligned `.asft` v2** ([ASFT_FORMAT.md](docs/ASFT_FORMAT.md) + `convert_to_asft.py`): pre-transposed Coalesced SoA `uint4[K/32, N]` (`+8` nibbles), binary TOC (zero JSON), all 50 DiT layers + Adapter + `SolH3DWDHead` in one file |
| **Tri-Engine GEMM Scheduler** | W4A8 GEMM + SVDQuant low-rank branch + fused Dual-SwiGLU | **[Tri-Engine Scheduler](docs/TRI_ENGINE_SCHEDULER.md)**: **Hexagon V73 NPU (`4.41 TOPS`, `cos=0.9998`) + Adreno 740 Vulkan 1.3 W4A8 `dp4a` (`443 GFLOPS`) + ARM64 `SDOT`** running concurrently with 10% CPU headroom (automatic `r_npu=0` fallback on non-NPU devices) |
| **Memory Streaming** | Per-block weight streaming without holding the 33B DiT in RAM | Double-buffered **`RingFeeder`** (`madvise(MADV_WILLNEED)` prefetch + `MADV_DONTNEED` evict) + 2048-token chunked QKV / OutProj / FFN (`~5.6 GB` peak RAM even at `1376×768` 5s) |
| **Attention Accelerators** | FlashAttention-2, SageAttention INT8 (Smooth-K), Spark Sparse Attention + Sparge PV-Skip | `attn_neon.cpp` (ARM64 `SDOT` online-softmax Flash2/Sage INT8 + Tela-aligned Spark `min_rows=12288` & Step-0 dense warmup) + `attn_opencl.cpp` |
| **Step Caching & Token Pruning** | TeaCache, TaylorSeer (5+ steps), CodecOPSD / PCRG reference token pruning | `cache_plan.cpp` & `codecopsd.cpp` matching Tela's `plan/make.cpp` thresholds |
| **Adapters & Full Overlays** | `:branch` LoRA + Diffusers `[up, gate]` swap + Blocks 46–49 full FP16 overlays + AnyFlow 2.0 Horizon Basis | Full support for **pi-H3 1.5 (2-step & 4-step DWD)** and **AnyFlow 2.0 Ref2VA (4-step)** with 4-row NEON FP16 tiling |
| **On-Device RGB Decoding** | `SolH3DWDHead` (8-block shifted `5×16×16` windowed attention + 24-pair 3D RoPE + SwiGLU) | Pure C++20 + ARM64 NEON `dwd_decoder.cpp` with 256-row chunked FFN — decodes RGB frames directly on-device with **zero Video VAE** |

---

## Ready-to-Run `.asft` Weights ([`evankuo/ASFT`](https://huggingface.co/evankuo/ASFT))

Download single-file `.asft` models directly in the Android app (or via `huggingface-cli`):

| Model | Hugging Face Path (`evankuo/ASFT`) | Size | Notes |
| :--- | :--- | :---: | :--- |
| **pi-H3 1.5 2-Step DWD** | `minimax-h3-int4/minimax-h3-pih3-2step-dwd.asft` | `14.51 GiB` | Fastest T2V/I2V + embedded `SolH3DWDHead` |
| **pi-H3 1.5 4-Step DWD** | `minimax-h3-int4/minimax-h3-pih3-4step-dwd.asft` | `14.51 GiB` | High-quality 4-step T2V/I2V + embedded `SolH3DWDHead` |
| **Ref2VA 4-Step AnyFlow2** | `minimax-h3-int4/minimax-h3-ref2va-4step-anyflow2.asft` | `13.56 GiB` | Subject-consistent Ref2VA video+audio |

---

## On-Device Benchmarks & Demo Videos (Qualcomm Snapdragon 8 Gen 2 / QCS8550, 16 GB RAM)

🎬 **[Watch All Timed On-Device Demo Videos on GitHub Pages → https://scsonic.github.io/android-tela/](https://scsonic.github.io/android-tela/)**

| Demo / Model | Resolution | Frames | Steps | Format & Engine | Elapsed Time | Speedup vs SafeTensors |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `pi-H3 1.5` Coastal Ferrari | `512×320` | 22 | 2 | **`.asft` Tri-Engine (NPU + Vulkan + CPU)** | **`6m 25s`** (`1.85–2.38s/layer`) | **`3.0×`** (vs `19m 18s`) |
| `pi-H3 1.5` Car / Cyberpunk / Basketball / Waterfall (×4) | `1376×768` | 22 | 2 | **`.asft` Tri-Engine (NPU + Vulkan + CPU)** | **`41m 13s – 41m 22s`** (`15.5s/layer`) | **`2.35×`** (vs `1h 36m 58s`) |
| `pi-H3 1.5` Coastal Ferrari (HD 5s) | `1376×768` | 124 (5s) | 2 | **`.asft` Tri-Engine (NPU + Vulkan + CPU)** | **`9h 02m 08s`** | **`1.83×`** (vs `16h 30m 26s`) |
| `pi-H3 1.5` Surfing / Basketball / Cyberpunk (5s) | `960×544` / `544×960` | 124 (5s) | 2 | Legacy `.safetensors` Hybrid OpenCL+CPU | `5h 19m – 5h 20m` | baseline |

---

## Build Android App from Source

```bash
cd android-app
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

For headless CLI builds (`pih3_cli`), see **[docs/CLI_GUIDE.md](docs/CLI_GUIDE.md)**.

## Roadmap

- **Android (ARM64 NEON `i8mm` + Adreno OpenCL)**: Available now via [GitHub Releases](https://github.com/scsonic/android-tela/releases/latest).
- **iOS (`ios-app/`, Apple Silicon / Metal)**: **Coming Soon**.

---

## Acknowledgements

- **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** — Reference W4A8 quantization layout, Spark/Sage/Flash attention architecture, TeaCache/TaylorSeer/CodecOPSD planners, and `SolH3DWDHead` specification.
- **[MiniMax-H3](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4)** & **[Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3)** — Base video diffusion model and 2/4-step DWD distillation adapters.
