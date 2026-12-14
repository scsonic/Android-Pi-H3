#!/usr/bin/env python3
"""
Run on Google Colab (A100/L4):
Downloads official Comfy-Org/MiniMax-H3 qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors (15.69 GB),
loads it with ComfyUI's official CLIPType.MINIMAX (which extracts the exact 50th-layer
unnormalized hidden state expected by MiniMax-H3 / pi-H3), encodes 5 dynamic-scene prompts,
and saves [int32 L, int32 5120, float32[L*5120]] .bin files for Android MNN testing.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/h3_32b_work")
COMFY = WORK / "ComfyUI"
OUT = Path("/content/h3_32b_bins")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# 1. Clone ComfyUI (shallow) & install requirements
if not COMFY.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY / "requirements.txt"), "huggingface_hub"], check=False)

# 2. Download official MiniMax-H3 NVFP4 AWQ 32B Text Encoder
from huggingface_hub import hf_hub_download
te_path = hf_hub_download(
    repo_id="Comfy-Org/MiniMax-H3",
    filename="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    local_dir=str(WORK / "models"),
)
print(f"[OK] Downloaded NVFP4 32B text encoder: {te_path} ({os.path.getsize(te_path)/1e9:.2f} GB)", flush=True)

# 3. Load with ComfyUI official CLIPType.MINIMAX (exact 50th-layer unnormalized intermediate output!)
sys.path.insert(0, str(COMFY))
import numpy as np
import torch
if not torch.cuda.is_available():
    sys.argv = ["comfy", "--cpu"]
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
import comfy.sd
import comfy.model_management as mm

t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clip = comfy.sd.load_clip(
    ckpt_paths=[te_path],
    embedding_directory=None,
    clip_type=comfy.sd.CLIPType.MINIMAX,
    model_options={"load_device": dev, "offload_device": torch.device("cpu")},
)
print(f"[OK] Loaded ComfyUI CLIPType.MINIMAX on {dev} in {time.time() - t0:.1f}s", flush=True)

# Verify intermediate layer config on the loaded submodel
sm = getattr(clip.cond_stage_model, getattr(clip.cond_stage_model, "clip", "qwen3vl_32b"), None)
if sm is not None:
    print(f"[Config] layer={getattr(sm, 'layer', None)}, layer_idx={getattr(sm, 'layer_idx', None)}, layer_norm_hidden_state={getattr(sm, 'layer_norm_hidden_state', None)}", flush=True)

# 4. Five rich dynamic-scene prompts (official MiniMax-H3 format)
PROMPTS = [
    (
        "01_sports_basketball",
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic sports photography, an athletic basketball player sprinting into the paint and leaping high for a powerful one-handed slam dunk on an outdoor urban court at golden hour sunset, warm orange sunlight gleaming off the backboard and orange basketball, dynamic handheld tracking camera following the upward jump.\n\noverall_soundscape: Sneakers squeaking on asphalt, leather ball slapping palm, rim rattling and chain net swishing, distant street crowd cheering.\n\nnon_diegetic_music: Energetic upbeat hip-hop sports drums."
    ),
    (
        "02_sports_surfing",
        "integrated_multimodal_description: [Shot 1] Live-action, high-speed action cinematography, a skilled surfer carving aggressively across the steep face of a massive curling turquoise ocean wave, brilliant white sea spray erupting in bright tropical morning sunlight, dynamic water-level tracking shot keeping pace with the surfboard.\n\noverall_soundscape: Roaring ocean wave curling and crashing, rushing water slicing past the surfboard.\n\nnon_diegetic_music: Uplifting driving electric guitar and drums."
    ),
    (
        "03_driving_mountain",
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic low-angle aerial tracking shot, a sleek glossy red Ferrari sports car accelerating rapidly around a winding coastal mountain highway cliffside at golden sunset, warm amber light reflecting off the metallic red bodywork, deep blue ocean waves crashing far below.\n\noverall_soundscape: Deep roaring V8 sports car engine shifting gears, tires gripping asphalt, rushing coastal wind.\n\nnon_diegetic_music: Pulsing cinematic synthwave bassline."
    ),
    (
        "04_nature_waterfall",
        "integrated_multimodal_description: [Shot 1] Live-action, 4K National Geographic documentary cinematography, a towering multi-tiered waterfall thundering down dark mossy volcanic cliffs into a glowing emerald lagoon in a lush tropical rainforest, billowing white mist drifting through golden morning sunbeams, slow sweeping crane camera move.\n\noverall_soundscape: Powerful roaring cascade of falling water, gentle splashing ripples, distant rainforest birds calling.\n\nnon_diegetic_music: Peaceful orchestral strings."
    ),
    (
        "05_city_cyberpunk_rain",
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic anamorphic night shot, a motorcyclist in a dark jacket weaving swiftly through a rain-soaked neon Tokyo street at night, vibrant pink and cyan neon signs reflecting vividly on the wet black asphalt, raindrops streaking past the camera, fast low-angle tracking shot.\n\noverall_soundscape: Motorcycle engine humming and revving, tires hissing over wet pavement, steady rain falling on awnings.\n\nnon_diegetic_music: Moody electronic cyberpunk synth pulse."
    ),
]

meta = []
for name, prompt in PROMPTS:
    t1 = time.time()
    tokens = clip.tokenize(prompt)
    cond = clip.encode_from_tokens(tokens, return_pooled=False)
    if isinstance(cond, (tuple, list)):
        cond = cond[0]
    arr = cond[0].detach().float().cpu().numpy()  # [L, 5120]
    bin_path = OUT / f"text_embeds_32b_{name}.bin"
    with open(bin_path, "wb") as fp:
        np.array([arr.shape[0], arr.shape[1]], dtype=np.int32).tofile(fp)
        arr.astype(np.float32).tofile(fp)
    dt = time.time() - t1
    tok0_norm = float(np.linalg.norm(arr[0]))
    tok1_norm = float(np.linalg.norm(arr[1])) if arr.shape[0] > 1 else 0.0
    mean_norm = float(np.linalg.norm(arr[1:], axis=-1).mean()) if arr.shape[0] > 1 else tok0_norm
    info = {
        "name": name,
        "bin": bin_path.name,
        "shape": list(arr.shape),
        "tok0_norm": round(tok0_norm, 2),
        "tok1_norm": round(tok1_norm, 2),
        "mean_text_norm": round(mean_norm, 2),
        "has_nan": bool(np.isnan(arr).any()),
        "encode_sec": round(dt, 2),
        "prompt": prompt,
    }
    meta.append(info)
    print(f"[Encoded] {bin_path.name}: shape={arr.shape}, tok0_norm={tok0_norm:.1f}, mean_text_norm={mean_norm:.1f}, nan={info['has_nan']}, {dt:.2f}s", flush=True)

(OUT / "metadata_32b.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("ALL_32B_BINS_DONE", flush=True)
