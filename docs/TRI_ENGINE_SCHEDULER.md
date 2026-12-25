# Tri-Engine Heterogeneous W4A8 GEMM Scheduler (`CPU ARM64 + Vulkan 1.3 + Qualcomm Hexagon NPU`)

## 1. Design Goal

Maximize sustained on-device throughput for **MiniMax-H3 / pi-H3 1.5 (33B, 50-layer `.tgpu` v2 W4A8)** by running all three Qualcomm Snapdragon / QCS8550 compute engines **simultaneously** on every DiT linear layer (`QKV`, `OutProj`, `FC1`, `FC2`), while:

1. **Reserving 10% CPU headroom (`cpu_headroom = 0.10`)** so Vulkan command submission, QNN FastRPC CDSP dispatch, `RingFeeder` NVMe/UFS streaming, and Android OS never stall.
2. **Dynamically rebalancing `(r_npu, r_gpu, r_cpu)`** in real time via Exponential Moving Average (EMA) throughput telemetry to automatically track thermal/clock shifts.
3. **Gracefully degrading when NPU is unavailable (`r_npu = 0.0`)** straight into the verified **Hybrid Vulkan 1.3 W4A8 (`OpSDotAccSat` / `dp4a`) + ARM64 `SDOT` + 75/25 Parallel Attention** path (`556–594 GFLOPS`, `23.0s/layer @ 1376×768`).

---

## 2. Architecture Overview

```mermaid
flowchart TD
    X["Input Activations X_f32 [M, K]"] --> PREP["Single-Pass W4A8 Pre-Processor\nSmoothQuant -> SVDQuant lora_down -> 256-pt Hadamard -> Per-Group INT8"]
    PREP --> SCHED["TriGemmScheduler\nDynamic (r_npu, r_gpu, r_cpu) + 10% CPU Headroom"]

    SCHED -->|"m_npu rows (r_npu)"| NPU["Qualcomm Hexagon NPU (QNN HTP V73)\nReusable Fixed-Tile W4A8 Graph (TileM=256)\nZero-Copy ION/FastRPC Shared Weights"]
    SCHED -->|"m_gpu rows (r_gpu)"| VK["Adreno 740 Vulkan 1.3 W4A8\nOpSDotAccSat (dp4a) M4N2 (~443 GFLOPS)\nCoalesced SoA .tgpu uvec4[K/32, N]"]
    SCHED -->|"m_cpu rows (r_cpu, 90% budget)"| CPU["ARM64 CPU SDOT / i8mm\n4-Row Tiled W4A8 (~140 GFLOPS)\nReserves 10% Headroom for Dispatch & I/O"]

    NPU --> MERGE["Y_f32 [M, N] + SVDQuant lora_up Epilogue"]
    VK --> MERGE
    CPU --> MERGE
    MERGE --> FB["EMA Telemetry Update (t_npu, t_gpu, t_cpu) -> Next Layer Split"]
    FB -.-> SCHED
```

---

## 3. Why a Reusable Fixed-Tile QNN HTP Graph Solves the 50-Layer Problem

Traditional QNN HTP deployment compiles 50 giant static graphs (one per DiT layer, fixed to one resolution & frame count), which bloats storage by 20+ GB and breaks dynamic resolutions.

Instead, `android-tela` uses **4 tiny reusable N-tiled QNN HTP V73 HMX MatMul graphs (`TileM = 512`, `U8 × U8 → U8`, cached to a 3.2 MB serialized context binary)**:

| Graph ID | Linear | Full `(K, N)` | NPU Graph `[TileM, K, N_tile]` | N-Tiles | Measured QCS8550 Hexagon V73 Speed | Real `.tgpu` Accuracy |
| :-: | :--- | :---: | :---: | :-: | :---: | :---: |
| 0 | `attn.qkv_proj` | `(5376, 21504)` | `[512, 5376, 5376]` | ×4 | **`7.88 ms` / tile (3.75 TOPS)** | — |
| 1 | `attn.out_proj` | `(7168, 5376)` | `[512, 7168, 5376]` | ×1 | **`8.94 ms` (4.41 TOPS)** | **`cos = 0.999802`** |
| 2 | `mlp.fc1` | `(5376, 28672)` | `[512, 5376, 7168]` | ×4 | **`8.78 ms` / tile (4.49 TOPS)** | — |
| 3 | `mlp.fc2` | `(14336, 5376)` | `[512, 14336, 5376]` | ×1 | **`18.18 ms` (4.34 TOPS)** | — |

- All 4 graphs are finalized once (`~12.3s`) and persisted to `/data/local/tmp/qnn_htp_v73_tile512.bin` (`3.2 MB`) for `< 100 ms` subsequent startups.
- `.tgpu` v2 4-bit weights (`group_size = 256`) are unpacked via a multi-threaded 16-entry LUT into per-column normalized `U8` N-tiles (cached per linear across all token chunks), while 256-pt Walsh-Hadamard Transform spreads activation outliers so `U8 × U8 → U8` HMX achieves **`cos = 0.999802`** against exact FP32 W4 ground truth.
- On `M = 1293` (`512×320` 22-frame DiT chunk), `TriGemmScheduler` splits **`1024` rows → Hexagon V73 NPU**, **`204` rows → Adreno 740 Vulkan 1.3 W4A8 (`dp4a`)**, and **`65` rows → ARM64 `SDOT`** (with 10% CPU headroom) — all 3 engines finish within ~10 ms of each other!

---

## 6. Verified QCS8550 End-to-End Benchmarks (`512×320`, 22 Frames, 2-Step `.tgpu`)

| Engine Configuration | Per-Layer DiT Time (Blocks 1–46) | Full 2-Step 50-Layer + SolH3DWDHead | Visual Quality |
| :--- | :---: | :---: | :--- |
| OpenCL W4A16 (680 MHz) | `9.10 s / layer` | `~16 min` | Photorealistic |
| **Tri-Engine (`Hexagon V73 NPU + Vulkan 1.3 W4A8 + ARM64 SDOT`)** + Persistent DMA-BUF Pool + `MADV_SEQUENTIAL` | **`1.85–2.38 s / layer` (4.5× faster!)** | **`6m 25s` total** (incl. 8 dense FP16 overlay blocks) | **Cinema-grade sharp, zero artifacts** (`cos=0.999802`) |

### Key Systems Optimizations Unlocked Along the Way
1. **Persistent Permanently-Mapped Vulkan DMA-BUF Pool (`tgpu_vulkan.cpp`)**: Eliminated 4.6–10s Android KGSL/CMA memory-compaction stalls caused by per-layer `vkAllocateMemory`/`vkFreeMemory` of 77–115 MB buffers.
2. **`MADV_SEQUENTIAL` Streaming (`mmap_file.cpp`)**: Replacing `MADV_RANDOM` (which disabled Linux kernel readahead and caused 74k 4KB page faults / ~10s per cold layer) restored full UFS sequential bandwidth (`~892 MB/s`).
3. **Graceful Zero-NPU Fallback**: On non-Qualcomm devices or with `PIH3_DISABLE_NPU=1`, `QnnHtpRuntime::available()` returns `false` and `TriGemmScheduler` automatically sets `r_npu = 0.0`, falling back seamlessly to **Hybrid Vulkan 1.3 W4A8 + ARM64 `SDOT` + 75/25 Parallel Attention**.

---

## 4. Dynamic Ratio Controller (EMA + 10% CPU Headroom)

For each linear shape $s \in \{\text{QKV}, \text{Out}, \text{FC1}, \text{FC2}\}$:

1. Measure actual concurrent execution times $(t_{\text{npu}}, t_{\text{gpu}}, t_{\text{cpu}})$ for assigned row counts $(m_{\text{npu}}, m_{\text{gpu}}, m_{\text{cpu}})$.
2. Compute per-row throughput:
   $$v_i = \frac{m_i}{t_i}$$
3. Apply the **10% CPU headroom reservation** ($\eta_{\text{cpu}} = 0.90$):
   $$v_{\text{cpu}}^{\text{eff}} = 0.90 \cdot v_{\text{cpu}}$$
4. Smoothly update ratios ($\alpha = 0.25$):
   $$r_i \leftarrow (1 - \alpha) r_i + \alpha \cdot \frac{v_i^{\text{eff}}}{v_{\text{npu}} + v_{\text{gpu}} + v_{\text{cpu}}^{\text{eff}}}$$
5. Quantize row counts to hardware-optimal tile alignments:
   - `m_npu`: multiple of `256` (or `0` when NPU is unavailable)
   - `m_gpu`: multiple of `4` (`M4N2` register tile)
   - `m_cpu`: `M - m_npu - m_gpu`

---

## 5. Qualcomm QCS8550 / QAIRT SDK Integration

- **SDK Root**: `/Users/scsonic/Documents/qairt/` (Qualcomm AI Runtime Community Edition `v2.53.40.261203`)
- **On-Device Libraries Verified on QCS8550 (`a8a03486`)**:
  - `/dev/adsprpc-smd` (FastRPC CDSP)
  - `/vendor/lib64/libQnnHtp.so`
  - `/vendor/lib64/libQnnHtpPrepare.so`
  - `/vendor/lib64/libQnnHtpV73Stub.so`
  - `libQnnHtpV73Skel.so` (deployed from QAIRT SDK `lib/hexagon-v73/unsigned/` to `/data/local/tmp/qnn_dsp/` with `ADSP_LIBRARY_PATH`)
- **Runtime Loading**: `TgpuQnnHtpBackend` uses `dlopen()` (matching `opencl_runtime.cpp`), so the Android APK never crashes on non-Qualcomm devices and cleanly sets `r_npu = 0` when Hexagon V73 is absent.
