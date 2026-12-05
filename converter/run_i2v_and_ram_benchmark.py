#!/usr/bin/env python3
"""Run CC0 I2V demos + Higher-Resolution Peak RAM & Latency Profiling on Android."""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

ADB = "/Users/scsonic/Library/Android/sdk/platform-tools/adb"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
MODEL_DIR = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN"
BIN_DIR = "/data/local/tmp/pih3_bin"
OUT_ROOT = Path("/Users/scsonic/Documents/Android-Pi-H3/release_benchmarks/i2v_ram")
DEMO_OUT = Path("/Users/scsonic/Documents/Android-Pi-H3/demos/i2v")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
DEMO_OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    # Phase A: 3 CC0 I2V demos at 320x192 (2s = 48 frames)
    {
        "name": "i2v_01_waterfall_320x192",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_01_waterfall.png",
        "width": 320, "height": 192, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action nature cinematography, sunlit forest waterfall rushing briskly over mossy cliffs, bright white mist drifting upward through golden sunbeams, gentle breeze swaying green leaves, smooth slow camera push-in. overall_soundscape: Steady cascading waterfall and rustling forest foliage."
    },
    {
        "name": "i2v_02_mountain_lake_320x192",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_02_mountain_lake.png",
        "width": 320, "height": 192, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action scenic documentary shot, calm alpine lake gently rippling with golden autumn forest and jagged mountain reflections, soft wisps of clouds drifting across the deep blue sky, subtle panoramic camera glide. overall_soundscape: Gentle water lapping along the shore and crisp mountain breeze."
    },
    {
        "name": "i2v_03_cat_portrait_320x192",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_03_cat_portrait.png",
        "width": 320, "height": 192, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action warm indoor closeup, adorable fluffy grey kitten standing on its hind legs playfully pawing the air, bright golden eyes blinking curiously and ears twitching, warm shallow depth of field. overall_soundscape: Soft kitten purring and light paws patting."
    },
    # Phase B: Higher-resolution scaling & peak RAM calibration (2s = 48 frames)
    {
        "name": "hires_01_waterfall_512x320",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_01_waterfall.png",
        "width": 512, "height": 320, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action nature cinematography, sunlit forest waterfall rushing briskly over mossy cliffs, bright white mist drifting upward through golden sunbeams, smooth slow camera push-in."
    },
    {
        "name": "hires_02_mountain_lake_640x384",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_02_mountain_lake.png",
        "width": 640, "height": 384, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action scenic documentary shot, calm alpine lake gently rippling with golden autumn forest and mountain reflections, subtle panoramic camera glide."
    },
    {
        "name": "hires_03_cat_portrait_768x448",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_03_cat_portrait.png",
        "width": 768, "height": 448, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action warm indoor closeup, adorable fluffy grey kitten standing on its hind legs playfully pawing the air, bright golden eyes blinking curiously and ears twitching."
    },
    {
        "name": "hires_04_waterfall_832x480",
        "mode": "i2va",
        "image": "/data/local/tmp/i2v_inputs/cc0_01_waterfall.png",
        "width": 832, "height": 480, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action nature cinematography, sunlit forest waterfall rushing briskly over mossy cliffs, bright white mist drifting upward through golden sunbeams."
    },
]


def adb_out(cmd):
    p = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, timeout=20)
    return p.stdout.strip()


def read_mem_avail_kb():
    out = adb_out("grep MemAvailable /proc/meminfo")
    m = re.search(r"(\d+)", out)
    return int(m.group(1)) if m else 0


def run_case(c):
    name = c["name"]
    w, h, frames, steps = c["width"], c["height"], c["frames"], c["steps"]
    dev_out = f"/data/local/tmp/pih3_i2v_out/{name}"
    adb_out(f"rm -rf {dev_out} && mkdir -p {dev_out}")
    baseline_avail_kb = read_mem_avail_kb()

    stage_state = {"stage": "init"}
    mem_stats = {
        "baseline_avail_gb": round(baseline_avail_kb / (1024 * 1024), 3),
        "peak_vmhwm_gb": 0.0,
        "peak_vmrss_gb": 0.0,
        "peak_sys_delta_gb": 0.0,
        "stage_peaks": {},
    }
    stop_evt = threading.Event()

    def sampler():
        while not stop_evt.is_set():
            try:
                out = adb_out(
                    "PID=$(pidof pih3_diffusion_demo | awk '{print $1}'); "
                    "if [ -n \"$PID\" ]; then "
                    "  grep -E 'VmHWM|VmRSS' /proc/$PID/status 2>/dev/null; "
                    "fi; "
                    "grep MemAvailable /proc/meminfo"
                )
                hwm_m = re.search(r"VmHWM:\s+(\d+)", out)
                rss_m = re.search(r"VmRSS:\s+(\d+)", out)
                av_m = re.search(r"MemAvailable:\s+(\d+)", out)
                hwm_gb = int(hwm_m.group(1)) / (1024 * 1024) if hwm_m else 0.0
                rss_gb = int(rss_m.group(1)) / (1024 * 1024) if rss_m else 0.0
                av_kb = int(av_m.group(1)) if av_m else baseline_avail_kb
                delta_gb = max(0.0, (baseline_avail_kb - av_kb) / (1024 * 1024))

                if hwm_gb > mem_stats["peak_vmhwm_gb"]:
                    mem_stats["peak_vmhwm_gb"] = round(hwm_gb, 3)
                if rss_gb > mem_stats["peak_vmrss_gb"]:
                    mem_stats["peak_vmrss_gb"] = round(rss_gb, 3)
                if delta_gb > mem_stats["peak_sys_delta_gb"]:
                    mem_stats["peak_sys_delta_gb"] = round(delta_gb, 3)

                st = stage_state["stage"]
                sp = mem_stats["stage_peaks"].setdefault(st, {"max_rss_gb": 0.0, "max_sys_delta_gb": 0.0})
                if rss_gb > sp["max_rss_gb"]:
                    sp["max_rss_gb"] = round(rss_gb, 3)
                if delta_gb > sp["max_sys_delta_gb"]:
                    sp["max_sys_delta_gb"] = round(delta_gb, 3)
            except Exception:
                pass
            stop_evt.wait(2.0)

    t_sampler = threading.Thread(target=sampler, daemon=True)
    t_sampler.start()

    # Quote prompt safely for sh
    prompt_esc = c["prompt"].replace("'", "'\"'\"'")
    cmd = (
        f"LD_LIBRARY_PATH={BIN_DIR} {BIN_DIR}/pih3_diffusion_demo "
        f"{MODEL_DIR} 3 {c['mode']} {steps} {c['seed']} {w} {h} {frames} {dev_out} "
        f"{c['image']} '{prompt_esc}'"
    )
    print(f"\n=== Running {name} ({w}x{h}, {frames}f, {steps}step, {c['mode']}) ===", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [ADB, "shell", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    log_lines = []
    for line in proc.stdout:
        line_s = line.rstrip()
        log_lines.append(line_s)
        m = re.search(r"\[\s*\d+%\]\s+\[([^\]]+)\]", line_s)
        if m:
            stage_state["stage"] = m.group(1).strip()
        if any(k in line_s for k in ["[", "ERROR", "OOM", "CL_", "failed", "Saved", "Time", "Done"]):
            print("  ", line_s, flush=True)
    rc = proc.wait()
    elapsed = round(time.time() - t0, 1)
    stop_evt.set()
    t_sampler.join(timeout=3)

    # Pull frames & mux MP4 if succeeded
    mp4_path = None
    frame_count = 0
    if rc == 0:
        local_dir = OUT_ROOT / name
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([ADB, "pull", f"{dev_out}/.", str(local_dir)], check=False, stdout=subprocess.DEVNULL)
        pngs = sorted(local_dir.glob("frame_*.png"))
        frame_count = len(pngs)
        if frame_count > 0:
            mp4_path = DEMO_OUT / f"{name}.mp4"
            subprocess.run([
                FFMPEG, "-y", "-framerate", "24",
                "-i", str(local_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                "-movflags", "+faststart", str(mp4_path)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  OK: {elapsed}s, {frame_count}f, VmHWM={mem_stats['peak_vmhwm_gb']} GB, SysDelta={mem_stats['peak_sys_delta_gb']} GB -> {mp4_path.name}", flush=True)
    else:
        print(f"  FAILED (rc={rc}) after {elapsed}s! VmHWM={mem_stats['peak_vmhwm_gb']} GB, SysDelta={mem_stats['peak_sys_delta_gb']} GB", flush=True)

    adb_out(f"rm -rf {dev_out}")
    return {
        "name": name,
        "mode": c["mode"],
        "width": w,
        "height": h,
        "megapixels": round((w * h) / 1e6, 3),
        "frames": frames,
        "video_tokens": (frames // 4) * (w // 32) * (h // 32),
        "steps": steps,
        "rc": rc,
        "frame_count": frame_count,
        "elapsed_sec": elapsed,
        "mp4": str(mp4_path) if mp4_path else None,
        "memory": mem_stats,
    }


def main():
    summary_path = Path("/Users/scsonic/Documents/Android-Pi-H3/demos/i2v_ram_profile.json")
    results = []
    for c in CASES:
        res = run_case(c)
        results.append(res)
        summary_path.write_text(json.dumps(results, indent=2))
    print("\n=== ALL CASES FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
