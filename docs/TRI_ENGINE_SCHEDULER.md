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

Instead, `android-tela` uses **4 tiny reusable fixed-tile QNN HTP V73 W4A8 MatMul graphs** (one per MiniMax-H3 linear shape):

| Graph ID | Linear | `(K, N)` | Tile Rows (`TileM`) | Reusable Across |
| :-: | :--- | :---: | :---: | :--- |
| 0 | `attn.qkv_proj` | `(5376, 21504)` | `256` | All 50 layers, any resolution / frame count |
| 1 | `attn.out_proj` | `(7168, 5376)` | `256` | All 50 layers, any resolution / frame count |
| 2 | `mlp.fc1` | `(5376, 28672)` | `256` | All 50 layers, any resolution / frame count |
| 3 | `mlp.fc2` | `(14336, 5376)` | `256` | All 50 layers, any resolution / frame count |

- Weights (`q_packed`, `w_scale`) and activations (`x_i8`, `x_scale`) are passed via **FastRPC shared memory (`QnnMem_register` / ION)** so there is zero extra copy and zero 50-graph bloat.
- At `M = 2048` (one token chunk), `TriGemmScheduler` assigns e.g. `m_npu = 1024` (4 tiles of `256` on Hexagon V73), `m_gpu = 768` (on Adreno 740 Vulkan `dp4a`), and `m_cpu = 256` (on ARM64 `SDOT` with 10% headroom).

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
