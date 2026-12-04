#!/usr/bin/env python3
"""
Run 5 benchmark Pi-H3 videos (0.1 MP = 416x256, 5s = 120 frames, 2-step OpenCL)
on the connected Android phone, record exact compute time for each, pull frames
to Mac, and encode each into a playable 24fps H.264 MP4.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

OUT_ROOT = Path("/Users/scsonic/Documents/Android-Pi-H3/benchmark_videos")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

MODEL_DIR = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN"
BIN_DIR = "/data/local/tmp/pih3_bin"
WIDTH = 416
HEIGHT = 256
FRAMES = 120  # 5 seconds @ 24 fps
STEPS = 2

VIDEOS = [
    ("01_sports_basketball", 101, "integrated_multimodal_description: [Shot 1] Live-action, cinematic sports photography, a basketball player jumping high for a powerful slam dunk on an outdoor sunset court with warm orange sky, dynamic camera tracking.\n\noverall_soundscape: Sneakers squeaking on asphalt, crowd cheering, net swishing.\n\nnon_diegetic_music: Energetic upbeat sports drums."),
    ("02_sports_surfing", 202, "integrated_multimodal_description: [Shot 1] Live-action, action camera shot, a skilled surfer carving across a huge bright turquoise ocean wave with white sea spray flying in bright morning sunlight.\n\noverall_soundscape: Crashing ocean waves and rushing water.\n\nnon_diegetic_music: Uplifting acoustic guitar."),
    ("03_driving_mountain", 303, "integrated_multimodal_description: [Shot 1] Live-action, cinematic aerial drone tracking shot, a sleek bright red sports car speeding along a winding coastal mountain highway at golden hour overlooking the blue ocean.\n\noverall_soundscape: Deep sports car engine roaring and rushing wind.\n\nnon_diegetic_music: Driving electronic synth beat."),
    ("04_nature_waterfall", 404, "integrated_multimodal_description: [Shot 1] Live-action, National Geographic nature cinematography, a majestic tall waterfall cascading down lush mossy green cliffs into a crystal clear emerald river surrounded by misty tropical rainforest.\n\noverall_soundscape: Thundering waterfall, flowing water, and distant tropical birds.\n\nnon_diegetic_music: Peaceful ambient strings."),
    ("05_nature_aurora", 505, "integrated_multimodal_description: [Shot 1] Live-action, cinematic time-lapse photography, vibrant glowing green and purple northern lights aurora dancing smoothly across a starry night sky above snow-covered pine mountains and a calm reflective lake.\n\noverall_soundscape: Gentle arctic night wind.\n\nnon_diegetic_music: Ethereal soft piano and synth pads."),
]

ffmpeg_bin = shutil.which("ffmpeg")
results = []

for name, seed, prompt in VIDEOS:
    phone_out = f"/data/local/tmp/pih3_bench/{name}"
    local_dir = OUT_ROOT / name
    local_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = OUT_ROOT / f"{name}.mp4"

    print(f"\n================ [{name}] ({WIDTH}x{HEIGHT}, {FRAMES} frames, seed={seed}) ================", flush=True)
    subprocess.run(["adb", "shell", f"rm -rf {phone_out} && mkdir -p {phone_out}"], check=True)

    t0 = time.time()
    cmd = [
        "adb", "shell",
        f"LD_LIBRARY_PATH={BIN_DIR} {BIN_DIR}/pih3_diffusion_demo "
        f"{MODEL_DIR} 3 t2va {STEPS} {seed} {WIDTH} {HEIGHT} {FRAMES} {phone_out} \"{prompt}\""
    ]
    proc = subprocess.run(cmd)
    elapsed = time.time() - t0
    ok = (proc.returncode == 0)
    print(f"[{name}] Exit={proc.returncode} | Compute Time: {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)

    # Pull generated PNGs to Mac
    if ok:
        subprocess.run(["adb", "pull", f"{phone_out}/.", str(local_dir)], check=True)
        # Clean phone temp frames to keep phone storage tidy
        subprocess.run(["adb", "shell", f"rm -rf {phone_out}"], check=False)

        if ffmpeg_bin:
            subprocess.run([
                ffmpeg_bin, "-y", "-framerate", "24",
                "-i", str(local_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                str(mp4_path)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[{name}] Encoded MP4 -> {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB)", flush=True)

    results.append({
        "name": name,
        "seed": seed,
        "prompt": prompt,
        "resolution": f"{WIDTH}x{HEIGHT}",
        "megapixel": round((WIDTH * HEIGHT) / 1e6, 3),
        "frames": FRAMES,
        "duration_sec": 5,
        "steps": STEPS,
        "success": ok,
        "compute_seconds": round(elapsed, 2),
        "mp4_path": str(mp4_path) if mp4_path.exists() else None,
        "keyframe_path": str(local_dir / "frame_0060.png") if (local_dir / "frame_0060.png").exists() else str(local_dir / "frame_0000.png"),
    })
    (OUT_ROOT / "benchmark_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n================ ALL 5 VIDEOS DONE ================", flush=True)
print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
