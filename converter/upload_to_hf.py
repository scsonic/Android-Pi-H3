#!/usr/bin/env python3
"""
Reliable resumable batch uploader to Hugging Face (standard LFS via HF_HUB_DISABLE_XET=1,
commits in small 5-file batches so progress is immediately visible and never stalls).
Uploads: README.md, common/, sample_32b_text_bins/, demos/, text_encoder/, int4/, int8/.
"""
import argparse
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
import shutil
import time
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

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
    STAGE.mkdir(parents=True, exist_ok=True)
    link_or_copy(ROOT / "HF_README.md", STAGE / "README.md")
    link_or_copy(ROOT / "mnn_out/dit_in_proj_int4.mnn", STAGE / "common/dit_in_proj.mnn")
    link_or_copy(ROOT / "mnn_out/video_vae_encoder_int4.mnn", STAGE / "common/video_vae_encoder.mnn")
    link_or_copy(ROOT / "mnn_out/pih3_int8/attn_tile.mnn", STAGE / "common/attn_tile.mnn")
    link_or_copy(ROOT / "mnn_out/pih3_int8/adaln_t_table.bin", STAGE / "common/adaln_t_table.bin")
    link_or_copy(ROOT / "mnn_out/qwen3_vl_4b/tokenizer.txt", STAGE / "common/tokenizer.txt")

    for f in (ROOT / "mnn_out/qwen3_vl_4b_clipproj_v31").glob("qwen3_vl_4b_clipproj_v31_int4.mnn*"):
        link_or_copy(f, STAGE / "text_encoder" / f.name)

    for f in sorted((ROOT / "mnn_out/pih3_clean_int4").iterdir()):
        if f.is_file() and f.name not in ("attn_tile.mnn", "adaln_t_table.bin") and (f.name.endswith(".mnn") or f.name.endswith(".weight")):
            link_or_copy(f, STAGE / "int4" / f.name)

    for f in sorted((ROOT / "mnn_out/pih3_int8").iterdir()):
        if f.is_file() and f.name not in ("attn_tile.mnn", "adaln_t_table.bin") and (f.name.endswith(".mnn") or f.name.endswith(".weight")):
            link_or_copy(f, STAGE / "int8" / f.name)

    bins_dir = ROOT / "work_models/h3_32b_nvfp4_bins"
    if bins_dir.exists():
        for f in sorted(bins_dir.iterdir()):
            if f.is_file():
                link_or_copy(f, STAGE / "sample_32b_text_bins" / f.name)

    # Remove stale demos/ staging if present (never upload demos until approved)
    demos_stage = STAGE / "demos"
    if demos_stage.exists():
        shutil.rmtree(demos_stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    stage_files()
    api = HfApi()
    existing = set(api.list_repo_files(args.repo_id, repo_type="model"))

    # Weights-only resumable order (skip demos & README)
    order = ["sample_32b_text_bins", "common", "text_encoder", "int4", "int8"]
    to_upload = []
    for item in order:
        p = STAGE / item
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    rel = f.relative_to(STAGE).as_posix()
                    if rel not in existing:
                        to_upload.append((f, rel))

    print(f"[Upload] {len(to_upload)} files queued (skipping {len(existing)} already on HF)", flush=True)
    for i in range(0, len(to_upload), args.batch_size):
        batch = to_upload[i : i + args.batch_size]
        ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(fp)) for fp, rel in batch]
        names = ", ".join(rel for _, rel in batch)
        mb = sum(fp.stat().st_size for fp, _ in batch) / 1e6
        b_idx = i // args.batch_size + 1
        b_tot = (len(to_upload) + args.batch_size - 1) // args.batch_size
        print(f"[Batch {b_idx}/{b_tot}] Uploading {len(batch)} files ({mb:.1f} MB): {names}", flush=True)
        for attempt in range(1, 6):
            try:
                api.create_commit(
                    repo_id=args.repo_id,
                    repo_type="model",
                    operations=ops,
                    commit_message=f"Upload batch {b_idx}: {batch[0][1]}",
                )
                break
            except Exception as e:
                print(f"  [WARN] Attempt {attempt}/5 failed: {e}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(15 * attempt)
    print("HF_UPLOAD_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
