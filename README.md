# Android Pi-H3 (2-Step DWD, MNN OpenCL Layer-Streaming)

在 Android（及未來 iOS）行動裝置上透過 **MNN OpenCL** 分層串流計算執行 **pi-H3 1.5（MiniMax-H3 FL2VA Pruned 20B + 2-Step pi-Flow v2 + SolH3DWDHead）** 的開源專案，完整支援 **T2VA / I2VA / FL2VA** 與 **Qwen3-VL-4B** Text Encoder。

---

## 核心特色

* **嚴格單層串流（Layer-by-Layer Streaming）**：將 50 層 DiT 拆分為 `dit_block_XX_qkv_int4.mnn`（~61.6 MB）+ `dit_block_XX_ffn_int4.mnn`（~143.5 MB），推論時記憶體只常駐 1 層，大幅降低 8GB / 12GB / 16GB 手機的峰值 RAM。
* **Q-Tiled OpenCL FlashAttention**：透過 1.2 KB 無權重 `attn_tile.mnn` 在 Adreno OpenCL 上分塊計算 Attention，徹底消除長序列（5 秒 120 幀）的 `CL_INVALID_BUFFER_SIZE` 錯誤。
* **免 10 GB Video VAE Decoder（DWD）**：整合 8 層 `SolH3DWDHead`（`dwd_refiner_int4.mnn`，313.5 MB）直接預測像素；僅保留單幀 2D 折疊 INT8 的 `video_vae_encoder_int4.mnn`（116 MB）供 I2VA / FL2VA 編碼首尾幀。
* **輕量 Text Encoder**：以現成 `Qwen3-VL-4B-Instruct-MNN`（2.5 GB）+ `ClipProj v3.1`（25 MB）取代原本 32B 模型，並支援預先算好 `text_embeds_*.bin` 直接載入加速測試。
* **完整 Android App**：Jetpack Compose (Material 3) 三分頁介面（**生成參數 + 即時算力/RAM 預估標籤**、**持久化 Task Queue 與 MP4 封裝播放**、**主流手機晶片 GPU TFLOPS 預設設定**）。

---

## 相關儲存庫與模型下載（Hugging Face）

* **MNN 客製化分層引擎分支**：[`scsonic/MNN` (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android)
* **來源模型（Hugging Face）**：
  * DiT 底座（Pruned 20B）：[`unsloth/MiniMax-H3-GGUF`](https://huggingface.co/unsloth/MiniMax-H3-GGUF)
    * Android 12GB/16GB 推薦（高畫質 INT8 / 無二次量化 INT4）：`minimax_h3_fl2va_pruned-Q8_0.gguf`（21.4 GB）
    * iOS / 輕量快速測試：`minimax_h3_fl2va_pruned-Q4_K.gguf`（11.4 GB）
  * 2-Step DWD Adapter：[`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3)（`pi_h3_1_5_2step_dwd_adapter`）
  * Text Encoder：[`taobao-mnn/Qwen3-VL-4B-Instruct-MNN`](https://huggingface.co/taobao-mnn/Qwen3-VL-4B-Instruct-MNN)
  * 4B $\rightarrow$ 5120 投影適配器：[`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3)（`mmh3-4b-ClipProj-v3.1.safetensors`）

---

## 實機效能測試（Snapdragon 8 Gen 2 / Adreno 740, OpenCL INT4）

| 規格 | 幀數 / Tokens | 步數 | 實測耗時（單支） |
| :--- | :--- | :--- | :--- |
| `416 × 256` (0.106 MP) • 5 秒 | 120 幀 (~3,434 tokens) | 2 Steps | **~15.3 分鐘（~920 秒）** |

---

## 快速開始

### 1. 轉換 MNN 權重（本地 Mac 或 Google Colab）
* **Google Colab**：直接開啟 [`converter/colab_convert_pih3_mnn.ipynb`](converter/colab_convert_pih3_mnn.ipynb)。
* **本地轉換**：
  ```bash
  python3 converter/convert_dwd_and_outproj.py --gguf work_models/minimax_h3_fl2va_pruned-Q8_0.gguf --adapter work_models/pi_h3_1_5_2step_dwd_adapter.safetensors --output-dir mnn_out
  python3 converter/convert_video_vae_encoder.py --vae work_models/minimax_h3_video_vae_fp16.safetensors --output-dir mnn_out
  python3 converter/convert_pih3_gguf_to_mnn.py --gguf work_models/minimax_h3_fl2va_pruned-Q8_0.gguf --adapter work_models/pi_h3_1_5_2step_dwd_adapter.safetensors --output-dir mnn_out --quant-bits 4 --push-to-phone
  ```

### 2. 預先產生 Text Embedding `.bin`（加速手機測試）
```bash
python3 converter/precompute_text_embeds.py --mnn-dir mnn_out --output-dir text_bins --push-to-phone
```

### 3. 編譯 Android App
請先從 [`scsonic/MNN` (`br-PiH3-android`)](https://github.com/scsonic/MNN/tree/br-PiH3-android) 編譯 `arm64-v8a` OpenCL 動態庫放入 `android-app/app/src/main/jniLibs/arm64-v8a/`，再執行：
```bash
cd android-app
./gradlew testDebugUnitTest assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```
