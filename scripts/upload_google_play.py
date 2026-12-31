#!/usr/bin/env python3
"""Upload signed Android Tela (.aab) + Play Store icon/featureGraphic/screenshots/listings via Google Play API (resumable 2MB chunks)."""
import argparse
import os
import sys
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Google Play service account JSON path")
    ap.add_argument("--aab", required=True, help="Signed release .aab path")
    ap.add_argument("--package", default="com.scsonic.tela")
    ap.add_argument("--track", default="production", choices=["internal", "alpha", "beta", "production"])
    ap.add_argument("--icon", help="512x512 PNG icon")
    ap.add_argument("--feature", help="1024x500 PNG feature graphic")
    ap.add_argument("--screenshots", nargs="*", default=[], help="Phone screenshot PNGs")
    ap.add_argument("--version-name", default="0.4.0")
    ap.add_argument(
        "--notes",
        default=(
            "v0.4.0 arm64-v8a release: On-device MiniMax-H3 / pi-H3 1.5 video generation with "
            "ASFT 4KB-aligned layer streaming, Tri-Engine Hexagon NPU + Vulkan 1.3 W4A8 + ARM64 SDOT, "
            "LiteCa TTC step caching, Spectral Tracing 2D DCT-II diffusion, and SolH3DWDHead RGB decoding."
        ),
    )
    args = ap.parse_args()

    creds = service_account.Credentials.from_service_account_file(
        args.json,
        scopes=["https://www.googleapis.com/auth/androidpublisher"],
    )
    svc = build("androidpublisher", "v3", credentials=creds, cache_discovery=False)

    edit = svc.edits().insert(packageName=args.package, body={}).execute()
    eid = edit["id"]
    print(f"[Play] Created edit {eid} for {args.package}", flush=True)

    media = MediaFileUpload(args.aab, mimetype="application/octet-stream", chunksize=2 * 1024 * 1024, resumable=True)
    req = svc.edits().bundles().upload(packageName=args.package, editId=eid, media_body=media)
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            print(f"[Play] Uploading bundle: {int(status.progress() * 100)}%", flush=True)
    vcode = resp["versionCode"]
    print(f"[Play] Uploaded bundle! versionCode={vcode}, sha256={resp.get('sha256')}", flush=True)

    listings = {
        "en-US": {
            "language": "en-US",
            "title": "Android Tela",
            "shortDescription": "On-device AI video generation (MiniMax-H3 / pi-H3) with ASFT streaming.",
            "fullDescription": (
                "Android Tela brings bare-metal on-device AI video generation directly to Android smartphones using "
                "MiniMax-H3 / pi-H3 1.5 (2-step, 4-step, and Ref2VA 4-step) with ASFT (Android SafeTensors) "
                "4KB-aligned layer-by-layer streaming so 50-layer DiT models run smoothly without exhausting phone RAM.\n\n"
                "Key Features:\n"
                "- 100% On-Device Video Generation: Text-to-Video (T2V), Image-to-Video (I2V), and Reference-to-Video (Ref2VA)\n"
                "- ASFT Layer-by-Layer Streaming: Double-buffered RingFeeder keeps peak RAM flat across 50 DiT layers\n"
                "- Heterogeneous Tri-Engine Acceleration: Qualcomm Hexagon NPU (QNN HTP) + Adreno Vulkan 1.3 W4A8 + OpenCL + ARM64 NEON i8mm/SDOT\n"
                "- LiteCa TTC Step Caching & Spectral Tracing 2D DCT-II coarse-to-fine diffusion for faster 5-second & 4-step videos\n"
                "- Spark Sparse + SageAttention INT8 + PV-Skip attention kernels\n"
                "- Built-in SolH3DWDHead RGB decoder, prompt embedding cache, task queue, and Hugging Face model downloader"
            ),
        },
        "zh-TW": {
            "language": "zh-TW",
            "title": "Android Tela - 本機 AI 影片生成",
            "shortDescription": "手機離線 AI 影片生成（MiniMax-H3 / pi-H3），支援 ASFT 分層串流與三引擎加速。",
            "fullDescription": (
                "Android Tela 將 MiniMax-H3 / pi-H3 1.5（2-step、4-step 與 Ref2VA 4-step）帶到 Android 手機本機離線運算，"
                "採用專為行動端設計的 ASFT 4KB 對齊逐層串流容器，讓 50 層大型 DiT 模型在手機上穩定執行不爆 RAM。\n\n"
                "主要特色：\n"
                "- 100% 手機端離線影片生成：支援文生影片 (T2V)、圖生影片 (I2V) 與參考圖生影片 (Ref2VA)\n"
                "- ASFT 逐層串流與雙緩衝 RingFeeder：峰值記憶體維持低水位，不隨模型總容量暴漲\n"
                "- 異質三引擎加速：整合 Qualcomm Hexagon NPU (QNN HTP)、Vulkan 1.3 W4A8、OpenCL 與 ARM64 NEON i8mm/SDOT\n"
                "- LiteCa TTC 殘差步數快取與 Spectral Tracing 2D DCT-II 粗到細擴散，大幅加速 5 秒長片與 4 步生成\n"
                "- 內建 Spark Sparse + SageAttention INT8 注意力加速、SolH3DWDHead RGB 解碼、任務佇列與 Hugging Face 模型下載"
            ),
        },
    }

    for lang, body in listings.items():
        svc.edits().listings().update(packageName=args.package, editId=eid, language=lang, body=body).execute()
        print(f"[Play] Updated listing {lang}", flush=True)
        for img_type, path in [("icon", args.icon), ("featureGraphic", args.feature)]:
            if path and os.path.exists(path):
                m = MediaFileUpload(path, mimetype="image/png", resumable=False)
                res = svc.edits().images().upload(packageName=args.package, editId=eid, language=lang, imageType=img_type, media_body=m).execute()
                print(f"[Play] Uploaded {lang}/{img_type}: id={res.get('image', {}).get('id')}", flush=True)
        if args.screenshots:
            try:
                svc.edits().images().deleteall(packageName=args.package, editId=eid, language=lang, imageType="phoneScreenshots").execute()
            except HttpError:
                pass
            for sc in args.screenshots:
                if os.path.exists(sc):
                    m = MediaFileUpload(sc, mimetype="image/png", resumable=False)
                    svc.edits().images().upload(packageName=args.package, editId=eid, language=lang, imageType="phoneScreenshots", media_body=m).execute()
                    print(f"[Play] Uploaded {lang}/phoneScreenshots: {os.path.basename(sc)}", flush=True)

    notes_zh = f"v{args.version_name} 正式版：支援 ASFT 分層串流、Hexagon NPU + Vulkan W4A8 + ARM64 三引擎加速、LiteCa TTC 與 Spectral Tracing。"
    for st in ("completed", "draft"):
        try:
            body = {
                "track": args.track,
                "releases": [{
                    "name": f"{args.version_name} (arm64-v8a)",
                    "versionCodes": [str(vcode)],
                    "status": st,
                    "releaseNotes": [
                        {"language": "en-US", "text": args.notes},
                        {"language": "zh-TW", "text": notes_zh},
                    ],
                }],
            }
            svc.edits().tracks().update(packageName=args.package, editId=eid, track=args.track, body=body).execute()
            commit_res = svc.edits().commit(packageName=args.package, editId=eid).execute()
            print(f"[Play] SUCCESS! Committed edit={commit_res.get('id')} versionCode={vcode} track='{args.track}' status='{st}'!", flush=True)
            return
        except HttpError as e:
            print(f"[Play] Attempt status='{st}' failed: {e}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
