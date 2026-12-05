#!/usr/bin/env python3
"""Run Android Hybrid (INT4 DiT + INT8 Aux) verification + 0.5MP / 1.0MP 5s benchmarks
and record structured per-stage peak RAM & timing calibration logs.
"""
import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ADB = "/Users/scsonic/Library/Android/sdk/platform-tools/adb"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
MODEL_DIR = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN"
BIN_DIR = "/data/local/tmp/pih3_bin"
WORK_ROOT = Path("/Users/scsonic/Documents/Android-Pi-H3/work_models")
FRAMES_ROOT = WORK_ROOT / "android_hires_frames"
MP4_OUT = WORK_ROOT / "android_preview_mp4"
LOG_JSONL = WORK_ROOT / "android_calibration_log.jsonl"
LOG_MD = WORK_ROOT / "android_calibration_log.md"
FRAMES_ROOT.mkdir(parents=True, exist_ok=True)
MP4_OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    {
        "name": "android_hybrid_i2v_640x384_2s_cat",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux",
        "image": "/data/local/tmp/i2v_inputs/cc0_03_cat_portrait.png",
        "width": 640, "height": 384, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action warm indoor closeup, adorable fluffy grey kitten standing on its hind legs playfully pawing the air, bright golden eyes blinking curiously and ears twitching, warm shallow depth of field.",
    },
    {
        "name": "android_hybrid_t2v_640x384_2s_car",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux",
        "image": None,
        "width": 640, "height": 384, "frames": 48, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action, cinematic low-angle aerial tracking shot, a sleek glossy red Ferrari sports car accelerating rapidly around a winding coastal mountain highway cliffside at golden sunset, warm amber light reflecting off the metallic red bodywork, deep blue ocean waves crashing far below.",
    },
    {
        "name": "android_hybrid_t2v_960x544_5s_car_0p5mp",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux",
        "image": None,
        "width": 960, "height": 544, "frames": 120, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action, cinematic low-angle aerial tracking shot, a sleek glossy red Ferrari sports car accelerating rapidly around a winding coastal mountain highway cliffside at golden sunset, warm amber light reflecting off the metallic red bodywork, deep blue ocean waves crashing far below.",
    },
    {
        "name": "android_hybrid_t2v_1280x768_5s_car_1p0mp",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux",
        "image": None,
        "width": 1280, "height": 768, "frames": 120, "steps": 2, "seed": 42,
        "prompt": "integrated_multimodal_description: [Shot 1] Live-action, cinematic low-angle aerial tracking shot, a sleek glossy red Ferrari sports car accelerating rapidly around a winding coastal mountain highway cliffside at golden sunset, warm amber light reflecting off the metallic red bodywork, deep blue ocean waves crashing far below.",
    },
]


def adb_out(cmd):
    p = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, timeout=25)
    return p.stdout.strip()


def read_mem_avail_kb():
    out = adb_out("grep MemAvailable /proc/meminfo")
    m = re.search(r"(\d+)", out)
    return int(m.group(1)) if m else 0


def write_markdown_log():
    if not LOG_JSONL.exists():
        return
    rows = [json.loads(line) for line in LOG_JSONL.read_text().splitlines() if line.strip()]
    lines = [
        "# Android Pi-H3 Calibration Log (Snapdragon 8 Gen 2 / Adreno 740 OpenCL)",
        "",
        "| Timestamp | Case | Mode | Quant | Res (MP) | Frames | VidTok | RC | Elapsed | VmHWM (GB) | SysDelta (GB) | DiT Peak (GB) | DWD Peak (GB) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        sp = r.get("memory", {}).get("stage_peaks", {})
        dit_p = sp.get("dit_denoise", {}).get("max_sys_delta_gb", 0.0)
        dwd_p = sp.get("dwd_decode", {}).get("max_sys_delta_gb", 0.0)
        lines.append(
            f"| {r['timestamp']} | `{r['name']}` | {r['mode']} | {r['quant']} | "
            f"{r['width']}x{r['height']} ({r['megapixels']:.3f}) | {r['frames']} | {r['video_tokens']} | "
            f"{r['rc']} | {r['elapsed_sec']:.1f}s ({r['elapsed_sec']/60:.1f}m) | "
            f"{r['memory']['peak_vmhwm_gb']:.2f} | {r['memory']['peak_sys_delta_gb']:.2f} | "
            f"{dit_p:.2f} | {dwd_p:.2f} |"
        )
    LOG_MD.write_text("\n".join(lines) + "\n")


def run_case(c):
    name = c["name"]
    w, h, frames, steps = c["width"], c["height"], c["frames"], c["steps"]
    dev_out = f"/data/local/tmp/pih3_hires_out/{name}"
    adb_out(f"rm -rf {dev_out} && mkdir -p {dev_out}")
    baseline_avail_kb = read_mem_avail_kb()

    stage_state = {"stage": "init"}
    stage_times = {}
    last_stage_t = {"t": time.time(), "s": "init"}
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
            stop_evt.wait(2.5)

    t_sampler = threading.Thread(target=sampler, daemon=True)
    t_sampler.start()

    prompt_esc = c["prompt"].replace("'", "'\"'\"'")
    if c["mode"] == "i2va" and c["image"]:
        cmd = (
            f"LD_LIBRARY_PATH={BIN_DIR} {BIN_DIR}/pih3_diffusion_demo "
            f"{MODEL_DIR} 3 i2va {steps} {c['seed']} {w} {h} {frames} {dev_out} "
            f"{c['image']} '{prompt_esc}'"
        )
    else:
        cmd = (
            f"LD_LIBRARY_PATH={BIN_DIR} {BIN_DIR}/pih3_diffusion_demo "
            f"{MODEL_DIR} 3 t2va {steps} {c['seed']} {w} {h} {frames} {dev_out} "
            f"'{prompt_esc}'"
        )

    print(f"\n=== [{datetime.now().strftime('%H:%M:%S')}] Running {name} ({w}x{h}, {frames}f, {steps}step, {c['mode']}) ===", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [ADB, "shell", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_err = []
    for line in proc.stdout:
        line_s = line.rstrip()
        tail_err.append(line_s)
        if len(tail_err) > 25:
            tail_err.pop(0)
        m = re.search(r"\[\s*\d+%\]\s+\[([^\]]+)\]", line_s)
        if m:
            ns = m.group(1).strip()
            if ns != stage_state["stage"]:
                now = time.time()
                stage_times[last_stage_t["s"]] = round(stage_times.get(last_stage_t["s"], 0.0) + (now - last_stage_t["t"]), 1)
                last_stage_t["s"] = ns
                last_stage_t["t"] = now
                stage_state["stage"] = ns
        if any(k in line_s for k in ["[", "ERROR", "OOM", "CL_", "failed", "Killed", "cost time"]):
            print("  ", line_s, flush=True)
    rc = proc.wait()
    now = time.time()
    stage_times[last_stage_t["s"]] = round(stage_times.get(last_stage_t["s"], 0.0) + (now - last_stage_t["t"]), 1)
    elapsed = round(now - t0, 1)
    stop_evt.set()
    t_sampler.join(timeout=3)

    mp4_path = None
    frame_count = 0
    if rc == 0:
        local_dir = FRAMES_ROOT / name
        if local_dir.exists():
            shutil.rmtree(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([ADB, "pull", f"{dev_out}/.", str(local_dir)], check=False, stdout=subprocess.DEVNULL)
        pngs = sorted(local_dir.glob("frame_*.png"))
        frame_count = len(pngs)
        if frame_count > 0:
            mp4_path = MP4_OUT / f"{name}.mp4"
            subprocess.run([
                FFMPEG, "-y", "-framerate", "24",
                "-i", str(local_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-movflags", "+faststart", str(mp4_path)
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  OK: {elapsed}s ({elapsed/60:.1f}m), {frame_count}f, VmHWM={mem_stats['peak_vmhwm_gb']} GB, SysDelta={mem_stats['peak_sys_delta_gb']} GB -> {mp4_path.name}", flush=True)
    else:
        print(f"  FAILED (rc={rc}) after {elapsed}s! VmHWM={mem_stats['peak_vmhwm_gb']} GB, SysDelta={mem_stats['peak_sys_delta_gb']} GB", flush=True)

    adb_out(f"rm -rf {dev_out}")
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "device": "Snapdragon 8 Gen 2 (Adreno 740, 16GB RAM)",
        "name": name,
        "mode": c["mode"],
        "quant": c["quant"],
        "width": w,
        "height": h,
        "megapixels": round((w * h) / 1e6, 3),
        "frames": frames,
        "video_tokens": (frames // 4) * (w // 32) * (h // 32),
        "steps": steps,
        "rc": rc,
        "frame_count": frame_count,
        "elapsed_sec": elapsed,
        "stage_times_sec": stage_times,
        "mp4": str(mp4_path) if mp4_path else None,
        "memory": mem_stats,
        "error_tail": tail_err[-8:] if rc != 0 else [],
    }
    with LOG_JSONL.open("a") as f:
        f.write(json.dumps(record) + "\n")
    write_markdown_log()
    return record


def main():
    for c in CASES:
        run_case(c)
    print("\n=== ALL ANDROID CALIBRATION CASES FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
