#!/usr/bin/env python3
"""
Stage (via zero-copy hardlinks) and upload all converted MNN models, Text Encoder,
official 32B sample bins, demos, and Model Card to Hugging Face:
  evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN
"""
import argparse
import os
import shutil
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path("/Users/scsonic/Documents/Android-Pi-H3")
STAGE = ROOT / "hf_release_staging"


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_files():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True, exist_ok=True)

    # README.md
    link_or_copy(ROOT / "HF_README.md", STAGE / "README.md")

    # common/
    link_or_copy(ROOT / "mnn_out/dit_in_proj_int4.mnn", STAGE / "common/dit_in_proj.mnn")
    link_or_copy(ROOT / "mnn_out/video_vae_encoder_int4.mnn", STAGE / "common/video_vae_encoder.mnn")
    link_or_copy(ROOT / "mnn_out/pih3_int8/attn_tile.mnn", STAGE / "common/attn_tile.mnn")
    link_or_copy(ROOT / "mnn_out/pih3_int8/adaln_t_table.bin", STAGE / "common/adaln_t_table.bin")
    link_or_copy(ROOT / "mnn_out/qwen3_vl_4b/tokenizer.txt", STAGE / "common/tokenizer.txt")

    # text_encoder/
    te_dir = ROOT / "mnn_out/qwen3_vl_4b_clipproj_v31"
    for f in te_dir.glob("qwen3_vl_4b_clipproj_v31_int4.mnn*"):
        link_or_copy(f, STAGE / "text_encoder" / f.name)

    # int8/
    for f in sorted((ROOT / "mnn_out/pih3_int8").iterdir()):
        if f.is_file() and f.name not in ("attn_tile.mnn", "adaln_t_table.bin") and (f.name.endswith(".mnn") or f.name.endswith(".weight")):
            link_or_copy(f, STAGE / "int8" / f.name)

    # int4/
    for f in sorted((ROOT / "mnn_out/pih3_clean_int4").iterdir()):
        if f.is_file() and f.name not in ("attn_tile.mnn", "adaln_t_table.bin") and (f.name.endswith(".mnn") or f.name.endswith(".weight")):
            link_or_copy(f, STAGE / "int4" / f.name)

    # sample_32b_text_bins/
    bins_dir = ROOT / "work_models/h3_32b_nvfp4_bins"
    if bins_dir.exists():
        for f in sorted(bins_dir.iterdir()):
            if f.is_file():
                link_or_copy(f, STAGE / "sample_32b_text_bins" / f.name)

    # demos/ (any completed MP4s)
    rel_dir = ROOT / "release_benchmarks"
    if rel_dir.exists():
        for mp4 in sorted(rel_dir.rglob("*.mp4")):
            link_or_copy(mp4, STAGE / "demos" / mp4.name)
    # Also include the verified cinema-quality sample PNG
    sample_png = ROOT / "benchmark_videos/fixed_b46_49_32b_car_f0.png"
    if sample_png.exists():
        link_or_copy(sample_png, STAGE / "demos" / sample_png.name)

    total_files = sum(1 for _ in STAGE.rglob("*") if _.is_file())
    total_gb = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file()) / 1e9
    print(f"[Stage] Ready: {total_files} files ({total_gb:.2f} GB) in {STAGE}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    stage_files()
    api = HfApi()
    print(f"[Upload] Starting resumable upload_large_folder to {args.repo_id}...", flush=True)
    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(STAGE),
        num_workers=args.workers,
    )
    print("HF_UPLOAD_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
