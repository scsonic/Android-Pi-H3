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
    ap.add_argument("--version-name", default="0.4.3")
    ap.add_argument("--draft-only", action="store_true", help="Commit as draft without submitting for review")
    ap.add_argument(
        "--notes",
        default=(
            "v0.4.3 arm64-v8a release: Renamed to Android MiniMax-H3, added first-launch MiniMax-H3 "
            "License Agreement consent dialog, 16 KB ELF alignment (0x4000), and About & Credits page."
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
            "title": "Android MiniMax-H3",
            "shortDescription": "On-device MiniMax-H3 & pi-H3 2-Step AI video generation (Tela + ASFT).",
            "fullDescription": (
                "Android MiniMax-H3 is an on-device Android video generation studio inspired by sfumato-ai/tela, "
                "bringing MiniMax-H3 and pi-H3 1.5 (2-Step, 4-Step, and Ref2VA 4-Step) directly to Android smartphones "
                "using ASFT (Android SafeTensors) 4KB-aligned layer-by-layer streaming so 50-layer DiT models run smoothly "
                "without exhausting mobile RAM.\n\n"
                "Key Features:\n"
                "- 100% On-Device Video + Audio Generation: T2VA, I2VA, FL2VA, and Ref2VA\n"
                "- Supports MiniMax-H3, pi-H3 2-Step & 4-Step distilled models, and SolH3DWDHead RGB decoding\n"
                "- ASFT Layer-by-Layer Streaming: Double-buffered RingFeeder keeps peak RAM flat across 50 DiT layers\n"
                "- Tri-Engine Heterogeneous Acceleration: Qualcomm Hexagon NPU (QNN HTP) + Vulkan 1.3 W4A8 + OpenCL + ARM64 NEON i8mm/SDOT\n"
                "- LiteCa TTC Step Caching, Spectral Tracing 2D DCT-II diffusion, and Spark + SageAttention INT8\n\n"
                "Open-Source Credits & Links:\n"
                "- Tela Engine (upstream): https://github.com/sfumato-ai/tela\n"
                "- MiniMax-H3 INT4: https://huggingface.co/sfumato-ai/MiniMax-H3-INT4\n"
                "- pi-H3 2-Step / 4-Step: https://huggingface.co/sfumato-ai/pi-H3\n"
                "- Android MiniMax-H3 GitHub: https://github.com/scsonic/android-tela\n"
                "- ASFT Models & Format: https://huggingface.co/evankuo/ASFT"
            ),
        },
        "zh-TW": {
            "language": "zh-TW",
            "title": "Android MiniMax-H3 - 本機 AI 影片生成",
            "shortDescription": "基於 Tela、MiniMax-H3 與 pi-H3 2-Step 的手機離線 AI 影片生成（ASFT 串流）。",
            "fullDescription": (
                "Android MiniMax-H3 是參考開源專案 sfumato-ai/tela 打造的 Android 手機本機離線 AI 影片生成應用，"
                "完整支援 MiniMax-H3 與 pi-H3 1.5（pi-H3 2-Step、4-Step 與 Ref2VA 4-Step），並採用專為行動端設計的 "
                "ASFT 4KB 對齊逐層串流容器，讓 50 層大型 DiT 模型在手機上穩定執行不爆 RAM。\n\n"
                "主要特色：\n"
                "- 100% 手機端離線影片與音訊生成：支援文生影片 (T2VA)、圖生影片 (I2VA)、首尾幀 (FL2VA) 與參考圖 (Ref2VA)\n"
                "- 支援 MiniMax-H3、pi-H3 2-Step / 4-Step 蒸餾模型與 SolH3DWDHead 直接解碼\n"
                "- ASFT 逐層串流與雙緩衝 RingFeeder：峰值記憶體維持低水位\n"
                "- 異質三引擎加速：整合 Qualcomm Hexagon NPU (QNN HTP)、Vulkan 1.3 W4A8、OpenCL 與 ARM64 NEON i8mm/SDOT\n"
                "- LiteCa TTC 殘差步數快取、Spectral Tracing 2D DCT-II 粗到細擴散與 Spark + SageAttention INT8\n\n"
                "開源專案致謝與連結：\n"
                "- Tela 上游引擎：https://github.com/sfumato-ai/tela\n"
                "- MiniMax-H3 模型：https://huggingface.co/sfumato-ai/MiniMax-H3-INT4\n"
                "- pi-H3 2-Step / 4-Step：https://huggingface.co/sfumato-ai/pi-H3\n"
                "- Android MiniMax-H3 GitHub：https://github.com/scsonic/android-tela\n"
                "- ASFT 模型與格式：https://huggingface.co/evankuo/ASFT"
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
    statuses = ("draft",) if args.draft_only else ("completed", "draft")
    for st in statuses:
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
