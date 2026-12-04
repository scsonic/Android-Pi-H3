#!/usr/bin/env python3
"""
Run full INT8 and clean INT4 benchmark suite on the connected Android phone:
  1. 5 official 32B NVFP4 text_embeds_*.bin prompts at 320x192 (0.061 MP, 5s = 120 frames, 2-step)
  2. Multi-resolution small demos on 03_driving_mountain:
       - 256x160 (0.041 MP, 2s = 48 frames)
       - 320x192 (0.061 MP, 2s = 48 frames)
       - 416x256 (0.106 MP, 2s = 48 frames)
  First runs full suite in INT8 (already on phone), then swaps phone to clean Q8_0->INT4
  and runs the exact same suite in INT4, writing benchmark_summary.json and benchmark_table.md!
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/Users/scsonic/Documents/Android-Pi-H3")
OUT_ROOT = ROOT / "release_benchmarks"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

MODEL_DIR = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN"
BIN_DIR = "/data/local/tmp/pih3_bin"
TEXT_BINS_32B = f"{MODEL_DIR}/text_bins_32b"

FIVE_VIDEOS = [
    ("01_sports_basketball", 101, f"{TEXT_BINS_32B}/text_embeds_32b_01_sports_basketball.bin"),
    ("02_sports_surfing", 202, f"{TEXT_BINS_32B}/text_embeds_32b_02_sports_surfing.bin"),
    ("03_driving_mountain", 108, f"{TEXT_BINS_32B}/text_embeds_32b_03_driving_mountain.bin"),
    ("04_nature_waterfall", 404, f"{TEXT_BINS_32B}/text_embeds_32b_04_nature_waterfall.bin"),
    ("05_city_cyberpunk_rain", 505, f"{TEXT_BINS_32B}/text_embeds_32b_05_city_cyberpunk_rain.bin"),
]

SMALL_RES_DEMOS = [
    ("res_256x160_2s", 256, 160, 48, 108, f"{TEXT_BINS_32B}/text_embeds_32b_03_driving_mountain.bin"),
    ("res_320x192_2s", 320, 192, 48, 108, f"{TEXT_BINS_32B}/text_embeds_32b_03_driving_mountain.bin"),
    ("res_416x256_2s", 416, 256, 48, 108, f"{TEXT_BINS_32B}/text_embeds_32b_03_driving_mountain.bin"),
]

ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def run_one(quant: str, name: str, width: int, height: int, frames: int, seed: int, bin_path: str) -> dict:
    phone_out = f"/data/local/tmp/pih3_rel_{quant}_{name}"
    local_dir = OUT_ROOT / quant / name
    local_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = OUT_ROOT / quant / f"{name}_{quant}.mp4"

    print(f"\n==== [{quant.upper()}] {name} ({width}x{height}, {frames}f, seed={seed}) ====", flush=True)
    subprocess.run(["adb", "shell", f"rm -rf {phone_out} && mkdir -p {phone_out}"], check=True)

    t0 = time.time()
    cmd = [
        "adb", "shell",
        f"LD_LIBRARY_PATH={BIN_DIR} {BIN_DIR}/pih3_diffusion_demo "
        f"{MODEL_DIR} 3 t2va 2 {seed} {width} {height} {frames} {phone_out} {bin_path}"
    ]
    proc = subprocess.run(cmd)
    elapsed = time.time() - t0
    ok = (proc.returncode == 0)
    print(f"[{quant.upper()}] {name}: exit={proc.returncode}, time={elapsed:.1f}s ({elapsed/60:.2f}m)", flush=True)

    if ok:
        subprocess.run(["adb", "pull", f"{phone_out}/.", str(local_dir)], check=True)
        subprocess.run(["adb", "shell", f"rm -rf {phone_out}"], check=False)
        if Path(ffmpeg_bin).exists():
            subprocess.run([
                ffmpeg_bin, "-y", "-framerate", "24",
                "-i", str(local_dir / "frame_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(mp4_path),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  -> MP4: {mp4_path.name} ({mp4_path.stat().st_size/1e6:.2f} MB)", flush=True)

    return {
        "quant": quant,
        "name": name,
        "width": width,
        "height": height,
        "megapixel": round((width * height) / 1e6, 3),
        "frames": frames,
        "duration_sec": round(frames / 24.0, 2),
        "seed": seed,
        "success": ok,
        "compute_seconds": round(elapsed, 1),
        "mp4": str(mp4_path) if mp4_path.exists() else None,
    }


def swap_phone_to_clean_int4():
    src = ROOT / "mnn_out/pih3_clean_int4"
    print("\n==== Swapping phone from INT8 -> Clean Q8_0-sourced INT4 ====", flush=True)
    subprocess.run(["adb", "shell", f"rm -f {MODEL_DIR}/dit_block_*_int8.mnn {MODEL_DIR}/dwd_refiner_int8.mnn* {MODEL_DIR}/token_refiner_int8.mnn* {MODEL_DIR}/dit_out_proj_int8.mnn"], check=True)
    for f in sorted(src.iterdir()):
        if f.is_file() and (f.name.endswith(".mnn") or f.name.endswith(".weight") or f.name == "adaln_t_table.bin"):
            subprocess.run(["adb", "push", str(f), f"{MODEL_DIR}/{f.name}"], check=True, stdout=subprocess.DEVNULL)
    print("[OK] Clean INT4 deployed to phone!", flush=True)


def write_markdown_table(results: list):
    by_key = {(r["quant"], r["name"]): r for r in results}
    lines = [
        "### 1. Five Dynamic-Scene Benchmark (320x192, 5s = 120 frames, 2-step, Snapdragon 8 Gen 2 OpenCL)",
        "",
        "| Scene | Resolution | Frames (24fps) | INT8 Time | INT4 Time | Speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, _, _ in FIVE_VIDEOS:
        r8 = by_key.get(("int8", name))
        r4 = by_key.get(("int4", name))
        t8 = f"{r8['compute_seconds']:.1f}s ({r8['compute_seconds']/60:.1f}m)" if r8 else "Pending"
        t4 = f"{r4['compute_seconds']:.1f}s ({r4['compute_seconds']/60:.1f}m)" if r4 else "Pending"
        sp = f"{r8['compute_seconds']/r4['compute_seconds']:.2f}x" if (r8 and r4 and r4["compute_seconds"] > 0) else "-"
        lines.append(f"| `{name}` | 320x192 (0.061 MP) | 120 (5.0s) | {t8} | {t4} | {sp} |")

    lines += [
        "",
        "### 2. Multi-Resolution Scaling (Red Sports Car, 2s = 48 frames, 2-step, Snapdragon 8 Gen 2 OpenCL)",
        "",
        "| Preset | Resolution | Megapixels | Frames | INT8 Time | INT4 Time |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, w, h, fr, _, _ in SMALL_RES_DEMOS:
        r8 = by_key.get(("int8", name))
        r4 = by_key.get(("int4", name))
        t8 = f"{r8['compute_seconds']:.1f}s ({r8['compute_seconds']/60:.1f}m)" if r8 else "Pending"
        t4 = f"{r4['compute_seconds']:.1f}s ({r4['compute_seconds']/60:.1f}m)" if r4 else "Pending"
        lines.append(f"| `{name}` | {w}x{h} | {(w*h)/1e6:.3f} MP | {fr} (2.0s) | {t8} | {t4} |")

    (OUT_ROOT / "benchmark_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["int8", "int4"], choices=["int8", "int4"])
    args = parser.parse_args()

    summary_file = OUT_ROOT / "benchmark_summary.json"
    results = json.loads(summary_file.read_text()) if summary_file.exists() else []
    done_keys = {(r["quant"], r["name"]) for r in results if r.get("success")}

    for quant in args.modes:
        if quant == "int4":
            swap_phone_to_clean_int4()
        for name, seed, bpath in FIVE_VIDEOS:
            if (quant, name) in done_keys:
                continue
            r = run_one(quant, name, 320, 192, 120, seed, bpath)
            results.append(r)
            summary_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            write_markdown_table(results)
        for name, w, h, fr, seed, bpath in SMALL_RES_DEMOS:
            if (quant, name) in done_keys:
                continue
            r = run_one(quant, name, w, h, fr, seed, bpath)
            results.append(r)
            summary_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
            write_markdown_table(results)

    print("\nALL_RELEASE_BENCHMARKS_DONE", flush=True)


if __name__ == "__main__":
    main()
