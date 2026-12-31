# Privacy Policy — Android Tela

**Effective Date:** December 31, 2026  
**App Name:** Android Tela  
**Package Name:** `com.scsonic.tela`  
**Developer:** SCSonic  
**Source Repository:** https://github.com/scsonic/android-tela

---

## 1. Overview (100% On-Device Processing)

**Android Tela** is an offline, on-device AI video and audio generation application powered by MiniMax-H3 / pi-H3 models and ASFT layer-by-layer streaming.

We respect your privacy. **Android Tela does not collect, transmit, sell, or share any personal data, prompts, images, generated videos, analytics, or advertising identifiers.** All AI inference happens locally on your Android device's CPU, GPU, and NPU.

## 2. Information We Collect

**None.** Android Tela:
- Does **not** require account creation or login.
- Does **not** collect personally identifiable information (name, email, phone number, location, or device IDs).
- Does **not** send your text prompts, reference photos, or generated videos to any external server.
- Does **not** include third-party advertising SDKs, crash-reporting trackers, or behavioral analytics.

## 3. Device Permissions Used

Android Tela requests only the minimum Android permissions required for local video generation:
- **`INTERNET` & `ACCESS_NETWORK_STATE`**: Used **only** when you explicitly tap to download open-source ASFT model weights from Hugging Face (`https://huggingface.co/evankuo/ASFT`). No personal data is sent in these requests.
- **`READ_MEDIA_IMAGES` / `READ_MEDIA_VIDEO` / `READ_EXTERNAL_STORAGE` / `WRITE_EXTERNAL_STORAGE`**: Used solely to load reference images you select for Image-to-Video (I2VA / FL2VA / Ref2VA), read local model files, and save generated videos to your device.
- **`WAKE_LOCK`**: Used solely to prevent the device from suspending active on-device video generation jobs.

## 4. Data Storage, Retention & Deletion

All prompt history, local text-embedding caches, downloaded model files, and generated videos are stored **exclusively on your device**. You have full control over this data and can delete tasks, cached files, or model weights at any time inside the app or by uninstalling the app / clearing app storage in Android Settings.

## 5. Third-Party Services

When you choose to download model files inside the app, your device connects directly to **Hugging Face** (`https://huggingface.co`). That download request is subject to [Hugging Face's Privacy Policy](https://huggingface.co/privacy). No third-party AI inference APIs are used.

## 6. Children's Privacy

Android Tela is intended for general adult audiences (18+) and is not directed to children under 13. Because the app collects no personal information, we do not knowingly collect data from children.

## 7. Changes to This Policy

We may update this Privacy Policy from time to time. Any updates will be published on this page with a revised Effective Date.

## 8. Contact

If you have any questions regarding this Privacy Policy, please contact the developer via GitHub Issues:  
https://github.com/scsonic/android-tela/issues

---

# 隱私權政策 — Android Tela（繁體中文）

**生效日期：** 2026 年 12 月 31 日  
**應用程式名稱：** Android Tela  
**套件名稱：** `com.scsonic.tela`  
**開發者：** SCSonic  
**開源專案頁面：** https://github.com/scsonic/android-tela

## 1. 總覽（100% 本機離線運算）

**Android Tela** 是一款在手機端離線執行的 AI 影片與音訊生成應用程式（採用 MiniMax-H3 / pi-H3 模型與 ASFT 分層串流技術）。

我們高度重視您的隱私。**Android Tela 不會蒐集、上傳、販售或分享任何個人資料、提示詞（Prompt）、參考圖片、生成影片、使用統計或廣告識別碼。** 所有 AI 推論均完全在您的 Android 裝置本機（CPU / GPU / NPU）執行。

## 2. 我們蒐集的資料

**無。** Android Tela：
- **不需要** 註冊帳號或登入。
- **不會** 蒐集任何可識別個人身分的資訊（姓名、電子郵件、位置、裝置 ID 等）。
- **不會** 將您的文字提示詞、參考圖片或生成結果傳送至任何開發者伺服器。
- **不包含** 任何第三方廣告 SDK、追蹤分析工具或使用者行為遙測。

## 3. 權限使用說明

Android Tela 僅申請本機影片生成所需的最小權限：
- **`INTERNET` / `ACCESS_NETWORK_STATE`**：僅在您主動點擊下載開源 ASFT 模型權重（來源：`https://huggingface.co/evankuo/ASFT`）時使用，不會夾帶任何個人資料。
- **`READ_MEDIA_IMAGES` / `READ_MEDIA_VIDEO` / `READ_EXTERNAL_STORAGE` / `WRITE_EXTERNAL_STORAGE`**：僅用於讀取您選擇的圖生影片參考圖片、讀取本機模型檔案，以及將生成的影片儲存至您的裝置。
- **`WAKE_LOCK`**：僅用於防止長時間本機影片運算中途因休眠而中斷。

## 4. 資料儲存、保留與刪除

所有任務紀錄、本機文字嵌入快取、模型權重與生成影片皆**僅儲存於您的手機本機**。您可隨時於 App 內刪除紀錄或模型檔案，或透過 Android 系統設定清除應用程式儲存空間／解除安裝以完全移除所有資料。

## 5. 第三方服務

僅當您主動透過內建下載器下載模型檔案時，裝置會直接連線至 **Hugging Face**（`https://huggingface.co`），該下載連線受 [Hugging Face 隱私權政策](https://huggingface.co/privacy) 規範。本應用程式不使用任何第三方雲端 AI 推論服務。

## 6. 兒童隱私

Android Tela 並非針對 13 歲以下兒童設計，且不蒐集任何個人資料。

## 7. 政策變更與聯絡方式

若本隱私權政策有任何更新，將於本頁面公告並更新生效日期。如有任何疑問，歡迎透過 GitHub Issues 聯繫開發者：  
https://github.com/scsonic/android-tela/issues
