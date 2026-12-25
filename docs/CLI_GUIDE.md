# `pih3_cli` — Headless Android ARM64 CLI & Benchmark Guide

For developers and researchers who want to run headless benchmarks, batch renders, or profile individual DiT layers directly over `adb`, `android-tela` includes a standalone C++20 ARM64 CLI binary (`pih3_cli`).

> Looking for the Android App instead? Download the ready-to-install Release APK from **[GitHub Releases](https://github.com/scsonic/android-tela/releases/latest)**.

---

## 1. Build `pih3_cli` for Android ARM64

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk
cmake -S native-engine -B native-engine/build_android_arm64 \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-30 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build native-engine/build_android_arm64 --target pih3_cli -j8
```

---

## 2. Convert to `.tgpu` v2 & Run on Android (Snapdragon 8 Gen 2 / QCS8550, 16 GB RAM)

Pack the official Tela `.safetensors` base + adapter once into a single self-contained `.tgpu` file (`~14.5 GiB`, 4KB-aligned, GPU-coalesced SoA, embedded `SolH3DWDHead`), then push both `.tgpu` and `pih3_cli`:

```bash
python3 converter/convert_tela_to_tgpu.py \
  --input minimax-h3-fl2va-int4.safetensors \
  --adapter pi_h3_1_5_2step_dwd_adapter.safetensors \
  --output pih3_2step_dwd.tgpu

adb push pih3_2step_dwd.tgpu /sdcard/pih3_models/pih3_2step_dwd.tgpu
adb push native-engine/build_android_arm64/pih3_cli /data/local/tmp/pih3_cli
adb shell chmod +x /data/local/tmp/pih3_cli
```

### Example: `512×320` or `1376×768` 22-Frame `pi-H3 1.5` 2-Step (100% `.tgpu`, Zero `.safetensors`)

When passing a `.tgpu` file, `--adapter` and `--dwd` are automatically loaded from the same `.tgpu` container:

```bash
adb shell "/data/local/tmp/pih3_cli \
  --checkpoint /sdcard/pih3_models/pih3_2step_dwd.tgpu \
  --text-bin /data/local/tmp/text_03_driving.bin \
  --size 512x320 --frames 22 --steps 2 \
  --backend hybrid --attn spark+sage \
  --out-dir /data/local/tmp/out_frames"
```

### Example: `960×544` or `544×960` 5-Second (124 Frames) Background Render

Wrap long runs with `nohup` so USB/Wi-Fi disconnects never interrupt rendering:

```bash
adb shell 'nohup /data/local/tmp/pih3_cli \
  --checkpoint /sdcard/pih3_models/pih3_2step_dwd.tgpu \
  --text-bin /data/local/tmp/text_embeds_32b_02_sports_surfing.bin \
  --size 960x544 --frames 124 --steps 2 --seed 101 \
  --backend hybrid --attn spark+sage \
  --out-dir /data/local/tmp/out_5s > /data/local/tmp/run_5s.log 2>&1 < /dev/null &'
```

---

## 3. CLI Options Reference

| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--checkpoint` | `<file.tgpu>` | Self-contained `.tgpu` v2 binary (auto-loads embedded Adapter & `SolH3DWDHead`; legacy `.safetensors` also supported) |
| `--adapter` | `<file.safetensors>` | Optional `pi-H3 1.5` 2/4-step DWD adapter or `AnyFlow 2.0` Ref2VA LoRA |
| `--dwd` | `<file.safetensors>` | Decode RGB `.ppm` frames directly on-device via `SolH3DWDHead` (zero Video VAE) |
| `--backend` | `neon` \| `opencl` \| `hybrid` | Compute backend (`hybrid` splits M rows across ARM64 `i8mm` + Adreno OpenCL) |
| `--attn` | `flash2` \| `sage` \| `spark` \| `spark+sage` | Attention kernel (`spark` activates automatically when `seq_len >= 12288` after Step 0) |
| `--size` | `WxH` (e.g. `960x544`, `544x960`, `1376x768`) | Output resolution (multiples of 32) |
| `--frames` | `22`, `124` (aligned to `17k + 5`) | Frame count (`22` ≈ 1s–2s, `124` ≈ 5.17s @ 24 fps) |
| `--steps` | `2` \| `4` | Denoising steps |
| `--text-bin` | `<file.bin>` | Precomputed Qwen3-VL text embedding (`[seq_len, 5120]` FP32) |
| `--out-dir` | `<dir>` | Output directory for `frame_XXXX.ppm` |
