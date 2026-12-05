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

# MiniMax-H3 / pi-H3 1.5 (2-Step DWD) — MNN Mobile Weights (INT8 & INT4) `[Working Draft]`

> **Work in Progress (Working Draft)**: Weights are currently uploading and undergoing ongoing INT4 / INT8 / I2V quality verification. Demo videos have been temporarily removed pending final visual review.

Pre-converted **MNN** weights for running **pi-H3 1.5 (`MiniMax-H3 FL2VA Pruned 20B` + `2-Step pi-Flow v2` + `SolH3DWDHead` Decoder-Free Pixel Refiner)** directly on **Android (OpenCL)** and **iOS / macOS (Metal / CPU)** with strict 1-layer streaming.

- **Android App & Converters**: [github.com/scsonic/Android-Pi-H3](https://github.com/scsonic/Android-Pi-H3)
- **Download Latest Android APK (GitHub Releases)**: [Android-Pi-H3 Releases](https://github.com/scsonic/Android-Pi-H3/releases)
- **MNN Layer-Streaming OpenCL Engine**: [github.com/scsonic/MNN (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)

---

## Repository Structure

| Folder | Contents | Size | Target Device |
|---|---|---:|---|
| `common/` | `dit_in_proj.mnn`, `video_vae_encoder.mnn`, `attn_tile.mnn`, `adaln_t_table.bin`, `tokenizer.txt` | ~340 MB | Required for all |
| `text_encoder/` | `qwen3_vl_4b_clipproj_v31_int4.mnn` (+ `.weight`) — exact 24-layer unnormalized `Qwen3-VL-4B` + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3) v3.1 + Token-0 `sink_out` (**0.928–0.941 cosine** vs official 32B NVFP4) | 2.85 GB | Android & iOS |
| `int8/` | 50 split `dit_block_XX_{qkv,ffn}_int8.mnn` (converted from `Q8_0` with full-weight blocks 46–49 DWD overwrites & SwiGLU LoRA alignment) + `token_refiner_int8.mnn` + `dwd_refiner_int8.mnn` + `dit_out_proj_int8.mnn` | ~20.0 GB | Android 12GB / 16GB RAM |
| `int4/` | 50 split clean `Q8_0`-sourced `dit_block_XX_{qkv,ffn}_int4.mnn` + `token_refiner_int4.mnn` + `dwd_refiner_int4.mnn` + `dit_out_proj_int4.mnn` | ~10.0 GB | iOS & 8GB–16GB Android |
| `sample_32b_text_bins/` | 5 precomputed official 32B NVFP4 50th-layer unnormalized `text_embeds_32b_*.bin` files + `metadata_32b.json` | ~11 MB | Fast DiT/DWD benchmarking |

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
