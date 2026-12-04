#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/scsonic/Documents/Android-Pi-H3"
WORK="$ROOT/work_models"
OUT="$ROOT/mnn_out"
MNN_CONVERT="/Users/scsonic/miniconda3/bin/MNNConvert"

echo "=== [1/3] Converting 50 DiT blocks + merging pi-H3 1.5 2-step LoRA -> MNN INT4 ==="
python3 "$ROOT/converter/convert_pih3_gguf_to_mnn.py" \
  --gguf "$WORK/minimax_h3_fl2va_pruned-Q4_K.gguf" \
  --adapter "$WORK/pi_h3_1_5_2step_dwd_adapter.safetensors" \
  --output-dir "$OUT" \
  --quant-bits 4 \
  --mnn-convert "$MNN_CONVERT"

echo "=== [2/3] Pushing all MNN weights to /sdcard/PiH3_MNN/ ==="
adb shell "mkdir -p /sdcard/PiH3_MNN/qwen3_vl_4b"
adb push "$OUT/." /sdcard/PiH3_MNN/

echo "=== [3/3] Verifying files on phone ==="
adb shell "ls -lh /sdcard/PiH3_MNN/ | head -n 20; du -sh /sdcard/PiH3_MNN"
