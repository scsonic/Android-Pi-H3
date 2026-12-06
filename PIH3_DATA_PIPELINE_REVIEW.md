# pi-H3 MNN 移植：資料處理邏輯與官方實作差異審查（2-step DWD 版本）

> **審查目標**：`pi_h3_1_5_2step_dwd_adapter`（pi-H3 1.5、2-step、DWD），疊在 `minimax_h3_fl2va_pruned` 上。
> **範圍**：只看資料處理／推論流程，未修改任何程式。審查日期：2026-12-05。
>
> **被審查的程式**
> - 引擎：`MNN/transformers/diffusion/engine/src/pih3_diffusion.cpp`（scsonic/MNN，branch `br-PiH3-android`；下文簡稱 `engine.cpp`）
> - 轉換器：`converter/convert_pih3_gguf_to_mnn.py`、`converter/convert_dwd_and_outproj.py`、`converter/convert_video_vae_encoder.py`、`converter/convert_qwen3_vl_4b_clipproj.py`、`converter/precompute_text_embeds.py`
> - App：`android-app/.../estimator/ComputeEstimator.kt`、`media/VideoMp4Muxer.kt`
>
> **對照的官方參考**（只讀原始碼，未執行）
> - ComfyUI 核心：`comfy/ldm/minimax/model.py`、`comfy/ldm/minimax/vae.py`、`comfy_extras/nodes_minimax_h3.py`、`comfy/text_encoders/minimax.py`
> - Lakonik/ComfyUI-piFlow：
>   - DWD 相關：`modules/architectures/{minimax_h3_dwd.py, dwd_head.py, sol_h3.py}`
>   - 取樣相關：`piflow_scheduler.py`、`modules/piflow_policies/dx.py`
>   - adapter key 對應：`lakonlab_loaders.py`
>   - 官方 workflow：`workflows/pi-H3-1_5-DWD.json`
> - Lakonik/LakonLab：`models/architectures/diffusers/minimax_h3.py`、`pipeline_minimax_h3.py`、`flow_euler_ode.py`
> - `Lakonik/pi-H3` model card；adapter safetensors 的 header（metadata 與所有 tensor 的形狀）
> - 本機的 `work_models/minimax_h3_fl2va_pruned-Q8_0.gguf`：只讀 tensor 名稱，以及 `rope.inv_freq` 的數值
>
> 行號以審查當下版本為準；上游更新後行號可能偏移，請用函式名稱定位。

---

## 0. 官方 2-step DWD 的完整參考流程（已確認）

以官方 workflow `pi-H3-1_5-DWD.json` 為準：

| 項目 | 官方值 |
|---|---|
| Sampler | `euler`，`BasicGuider`（**無 CFG、無 negative prompt**） |
| 排程 | `pi-Flow Scheduler [steps=2, min_raw_t=0, max_raw_t=1.0, final_step_size_scale=0.5]` |
| Shift | `MiniMaxH3SigmaShift [video=12, audio=3]` |
| σ（影片） | [1.0, 6/7, 0]，對應的 t_v = 1−σ = [0, 1/7] |
| σ（音訊） | [1.0, 0.6, 0]，對應的 t_a = [0, 0.4] |
| Policy | adapter metadata 為 `{"image":{"type":"DX","mode":"grid"},"audio":{...}}`，`proj_out` 為 [96, 5376]，即 N=1 grid。數學上等同純 Euler，沒有 GMM、substep 或 temperature |
| 預設解析度／長度 | 1344×768，**124 幀**（F 必須符合 17k+5），24 fps |
| 第 1 步（t_v=0） | 50 層 DiT → `norm_out`(t) → `proj_out`／`audio_proj_out` → Euler 更新 |
| 第 2 步（t_v=1/7） | 50 層 DiT 之後：<br>• **影片**：最終 hidden（只取 target video rows，不經過 `norm_out`）→ `dwd_norm_out`(t_v=1/7，有 SiLU，順序 scale, shift) → Sol DWD head → 像素<br>• **音訊**：`norm_out`(**t_a=0.4**) → `audio_proj_out` → Euler 更新 → audio VAE decode |
| Attention | workflow 裡的 `BlockSparseAttention` 是可選的加速；不用時為 dense attention，移植版用 dense，沒有問題 |

**2-step adapter 的內容**（從 header 確認）：
- 50 個 block 都有完整的 `adaln_proj.linear.weight` [96768, 8]；`adaln_proj.linear.bias` 只有 4 個 block 有。
- 46 個 block 在 `attn.to_out.0`、`ff.net.0.proj`、`ff.net.2` 上有 rank-64 LoRA；另外 4 個 block 的這三個權重是 full weight。
- **沒有 q/k/v 的 LoRA。**
- 新的 `norm_out`、`proj_out`、`audio_proj_out`，以及 `dwd_norm_out` 與 `dwd_pixel_refiner.*`，其中**包含 `first_frame_proj_out` [768, 2048]**。
- metadata 中沒有 `lora_alpha`，所以 scale = 1。

---

## 總結（針對 2-step）

| # | 嚴重度 | 問題 | 2-step 下的影響 |
|---|---|---|---|
| 1 | P0 | 幀數／latent 數規則錯誤（官方 17k+5，移植用 frames/4） | 時間軸、RoPE、DWD 輸出全部錯位 |
| 2 | P0 | DWD head 逐 latent 處理（T=1），沒有 5-latent 區塊，沒有使用 `first_frame_proj_out` | 影片最終像素的結構性錯誤 |
| 3 | P0 | 音訊 token 數少一半（stereo 應為 2·T_a rows） | 音訊時間軸只覆蓋一半；decoder 的輸入形狀錯誤 |
| 4 | P0 | AdaLN 的 per-segment timestep／tag 錯誤（text 與 cond rows） | 兩步、所有 50 層的調變都偏離官方 |
| 5 | P0 | Tokenizer 不是真正的 BPE | 文字條件錯誤；中文與 `<d>` 對白標籤都會壞 |
| 6 | P0 | `norm_out` 的調變固定在 t=0 | **第 2 步的音訊**使用錯誤調變（應為 t_a=0.4） |
| 7 | P2 | AdaLN 表的 4-step bins 錯誤；查表用最近值匹配 | 2-step 不受影響，但缺少 cond 需要的 0.999 bin（與 #4 相關） |
| 8–12 | P1 | Qwen 沒收到 keyframe 影像、keyframe 前處理、prompt 格式、MP4 沒有音軌、舊 precompute 腳本 | 見下文 |
| 13 | P2 | VAE encoder 的結構尚未驗證 | 影響 I2VA／FL2VA |

已確認一致、**不要改**的項目放在最後一節。

---

## P0：必修

### 1. 幀數與 latent 數規則錯誤

**官方**（`nodes_minimax_h3.py` 的 `align_frame_count` 與 `video_latent_t`）：
- 幀數必須滿足 `F % 17 == 5`，不符合時向上取到合法值。workflow 的預設是 124 幀（約 5 秒）。
- `T_lat = 2 if F <= 5 else ((F - 5) // 17) * 5 + 2`；124 幀對應 37 個 latent。
- 每個 latent 對應的像素幀數按 `FRAME_PER_TOKEN = (1, 4, 4, 4, 4)` 循環，也就是每 5 個 latent 對應 17 幀。

**移植**：
- `engine.cpp:691`、`:1297`：`tLat = frames / 4`。
- `ComputeEstimator.kt:86-87`：`frames = (durationSec * 24 / 4) * 4`，5 秒得到 120 幀、30 個 latent。

**矛盾**：`computeMMRoPE`（`engine.cpp:588-597`）已經採用 `(1,4,4,4,4)` 的時間間距，但 latent 數仍按「每個 latent 4 幀」計算。RoPE 時間軸、末幀 cond 的位置、音訊對齊因此全部錯位。

**修法**：App 與引擎都改成 17k+5 對齊（5s→124、10s→243 …），並使用官方的 `T_lat` 公式。Estimator 的 token 數也要同步修改。

### 2. DWD head 結構與官方不同（2-step 的影片輸出完全依賴它）

**官方**（`sol_h3.py`：`SolH3DWDHead.expand()` / `refine()`）：
- **時間分區**：Sol-ViT 以原生 **5-latent 區塊**為單位（block-major rows），在區塊內做 window attention。偶數層與奇數層交替使用兩組 shift。
- **Global rows**：每個區塊附加 4 個 `register_tokens` 和 1 個全零 row。移植的 4+1 做法正確，只是要改成「每個區塊一組」。
- **輸出投影**：
  - 每個區塊的**第 1 個 latent** 使用 `first_frame_proj_out`，輸出 `PATCH_T - FRAMES_TO_TRIM = 4 - 3 = 1` 幀，unpatchify 為 `view(H,W,3,1,16,16).permute(3,2,0,4,1,5)`。
  - 區塊內其餘 latent 使用 `proj_out`（3072），各輸出 4 幀，unpatchify 為 `view(n-1,H,W,3,4,16,16).permute(0,4,3,1,5,2,6)`。
  - 總輸出幀數 = F（例如 124）。
- **輸入**：`feature_expand` 之後的排列 `view(-1,h,w,2,2,D).permute(0,1,3,2,4,5)`，與移植版一致。`dwd_norm_out` 使用影片 segment 在最後一步的 t（t_v = 1/7），移植版也一致。

**移植**：
- `engine.cpp:1145-1168`：每個 latent 各自呼叫 DWD，輸入為 `[1,1,hTok,wTok,5376]`，固定輸出 4 幀。
- `convert_dwd_and_outproj.py:32-64`、`:197-229`：只為 T=1 建構 RoPE 與 mask，時間座標固定為 `lt = st % 5`。檔頭 docstring 提到 `first_frame_proj_out`，但程式沒有建構也沒有載入這個權重（adapter 裡確實有這個權重）。

**後果**：
- 沒有跨幀 attention，造成閃爍與不一致。pi-H3 1.5 的 DWD 正是靠 self-distillation 來減少閃爍，移植版把這部分抵銷了。
- 每個區塊的首幀被錯誤地展開成 4 幀。
- 總幀數錯誤。

**修法**：DWD 改成以 5-latent 區塊為輸入（時間維度可變），並照 `sol_h3.py` 與 ComfyUI `NonCausalViT3DDecoder` 的 `_build_geometry` 重建以下部分：
- window／shift
- 時間 RoPE
- 每個區塊的 global rows

同時匯出並使用 `first_frame_proj_out`。`runDwdDecode` 的存幀迴圈也要跟著改。

### 3. 音訊 token 數少一半

**官方**：
- 音訊 latent 為 `[1, 32, 2(stereo), T_a]`，`T_a = round(F / 24 * 40)`；124 幀對應 207。
- `pack_audio`（`model.py`）攤成 channel-major 的 **`2·T_a` rows**：先放 ch0 的 t0..T-1，再放 ch1 的 t0..T-1。
- 兩個聲道的 RoPE 都是 `t = cursor + arange(T_a)`、`h = 0`；`w` 在 ch0 取 w-grid 的第一個值，在 ch1 取最後一個值。

**移植**：
- `engine.cpp:698-699`：`audioTokens = int(dur * 40)`，算出的是 T_a 而不是 2·T_a，而且用截斷而非 round。
- `engine.cpp:634-641`：再把它切成 2 個聲道，每個聲道只有 T_a/2 個時間位置，所以音訊時間軸只覆蓋影片的一半。

**連帶問題**：
- `runAudioVaeDecode`（`engine.cpp:1192`）把資料以 `[1, audioTokens, 32]` 餵給 decoder。應該先 unpack 回 `[1, 32, 2, T_a]`，或確認 decoder MNN 的實際輸入佈局。
- `writeStereoWav32k`（`engine.cpp:81-114`）假設輸出是 interleaved stereo。如果 decoder 輸出 planar 的 `[1, 2, N]`，要先轉成 interleave。audio decoder 的轉換腳本不在 repo 內，需要確認。

### 4. AdaLN 的 per-segment timestep 與 modality tag 錯誤

**官方**（`model.py` 的 `SEG_TAG` 與 forward 中的 `seg_t`）：

```python
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "cond_audio": 2, ...}
seg_t   = {"text": t_v, "video": t_v, "audio": t_a,
           "cond": max(t_v, 0.999), "cond_audio": max(t_a, 1.0), ...}
# mod row = timestep_index * 3 + tag
```

**移植**（`engine.cpp:743-750`、`:798-800`、`:908-917`）在 2-step 下的對照：

| segment | 官方 tag @ t（第 1 步 / 第 2 步） | 移植 tag @ t |
|---|---|---|
| text | 1 @ **t_v**（0 / 1/7） | 1 @ **1.0** ❌ |
| cond（keyframe rows） | **0（video）** @ 0.999 / 0.999 | **1（text）** @ 1.0 ❌ |
| audio | 2 @ t_a（0 / 0.4） | 2 @ t_a ✅ |
| video | 0 @ t_v（0 / 1/7） | 0 @ t_v ✅ |

**修法**：
- text 改用 t_v。
- cond rows 改用 video tag，t = max(t_v, 0.999)。
- 目前 qkv/ffn 模組只吃固定的 3 個 modality slot，無法表達「同一 tag、不同 t」。要改成以 per-row index 查調變表，或把 adaln_mod 擴充成多於 3 個 slot。
- `adaln_t_table.bin` 要加入 0.999 的 bin（見 #7）。

### 5. Tokenizer 不是 Qwen 的 byte-level BPE

**位置**：`engine.cpp:221-273`

**問題**：
- 實作是對 vocab 做 greedy longest-match，不是 BPE merges，也沒有 pre-tokenize regex。即使是純英文，切出來的結果也常和 HF tokenizer 不同。
- 只把空白與 `\n` 對映成 byte-level 字元（`Ġ`／`Ċ`）。中文、emoji、全形標點、`\t` 等非 ASCII byte 都沒有經過 bytes→unicode 對映，無法匹配。
- 匹配失敗時 fallback 直接把 byte 值當作 token id，這是錯的。
- 官方 prompt 中的對白標籤 `<d>…</d>`（例如 workflow 範例 `<d>[English] In a world…</d>`）必須對應到 special token 151669 與 151670，greedy match 不保證做得到。
- `ids.resize(256)` 會截斷輸入。官方沒有長度上限，也不做 padding。pi-H3 1.5 建議的詳細分段 prompt 很容易超過 256 tokens。

**為什麼 benchmark 沒抓到**：benchmark 的 `.bin` 是在 PC 上用 HF `AutoTokenizer` 預先算的（`convert_qwen3_vl_4b_clipproj.py:280`）。

**修法**：改用正確的 byte-level BPE（MNN-LLM 的 tokenizer，或移植 merges 與 regex），並處理 added/special tokens。用 HF tokenizer 對中英混合以及含 `<d>` 的 prompt 驗證 token id 完全一致。取消 256 的上限。

### 6. `norm_out` 的調變固定在 t=0（影響 2-step 第 2 步的音訊）

**位置**：`convert_dwd_and_outproj.py:293`、`:310-311` 把 `out_mod = norm_out.linear(temb(t=0))` 直接烘進 `dit_out_proj` MNN。

**官方**（`FinalLayer._modulate`）：影片與音訊**各自用所屬 segment 的 t** 取調變。這一層不做 SiLU，順序是 (shift, scale)，移植在這兩點上正確。

**2-step 下的影響**：
- 第 1 步：t_v = t_a = 0，調變正確。
- 第 2 步：影片走 DWD，不經過 `norm_out`，所以不受影響。**音訊**的 t_a 應為 0.4，卻用了 t=0 的調變，**最終音訊 latent 因此錯誤**。

**修法**：`dit_out_proj` 改為接收 `out_mod` 輸入，或匯出 t=0 與 t=0.4 兩個版本，讓音訊在第 2 步使用 t_a=0.4 的版本。

---

## P1：功能差異與明確偏離

### 7.（降為 P2）AdaLN 表的 bins
- 2-step 需要的 bins 是 {0, 1/7, 0.4}，表中都有，正確。
- 修完 #4 之後還需要 **0.999**（cond rows）。text 改用 t_v 後就不再需要 1.0。
- 表中的 4-step bins（0.0811、0.1818、0.2609、0.4615）與實際的 4-step 排程不符（應為 t_v = 0.0323、0.1、0.3333；t_a = 0.1176、0.3077、0.6667），但只影響 4-step。
- `loadAdaLnTableForLayer`（`engine.cpp:667-675`）用最近 bin 匹配，錯誤會被悄悄吞掉。**建議距離超過 1e-4 就報錯。**

### 8. I2VA／FL2VA 沒有把 keyframe 影像送進文字編碼器
- **官方**：keyframe 也以 `"<Picture 1>: " <vision_start><image><vision_end> … <prompt>` 的形式送進 Qwen3-VL 的 vision 路徑。
- **移植**：只用文字（4B ClipProj 沒有 vision 路徑）。
- 這是已知的架構限制。pi-H3 1.5 主打 I2V 一致性，這一點對 I2VA／FL2VA 品質影響較大，至少要在文件中註明。
- 補充：32B→4B ClipProj 本身就是近似，README 已有說明。

### 9. Keyframe 前處理
- **官方 node**：首幀以 lanczos 拉伸；末幀以 lanczos cover 後 center crop。官方 workflow 在進 node 之前，也先用 `ImageScale [lanczos, center]` 對兩張圖做 center crop。
- **移植**（`engine.cpp:478`）：兩張圖都直接 `resize` 拉伸，使用 MNN 預設插值。長寬比不同時會變形。

### 10. Prompt 格式（pi-H3 1.5 特別敏感）
- model card 明確指出 pi-H3 1.5「more sensitive to the prompt」，短的或格式鬆散的 prompt 效果可能比 1.0 還差。
- 官方建議的分段格式：`integrated_multimodal_description: [Shot 1] … \n\noverall_soundscape: … \n\nnon_diegetic_music: …`，對白寫在 `<d>[English] …</d>` 中。
- App 直接送出使用者的自由文字（`PiH3ViewModel.kt:23` 的預設 prompt 也不是這個格式）。**建議在 UI 提供模板，或自動包成分段格式。**

### 11. MP4 沒有音軌
`VideoMp4Muxer.kt` 只有 video track，`audio.wav` 沒有被 mux 進去。

### 12. `precompute_text_embeds.py` 使用了 chat template
`precompute_text_embeds.py:86` 加上了 `<|im_start|>user …`，與官方「不加 template」的規則相反，而且用的也是 greedy tokenizer。這支腳本產生的 `.bin` 不能當參考，建議刪除或標記為 deprecated。

---

## P2：待驗證

### 13. VAE encoder 重建（`convert_video_vae_encoder.py`，只影響 I2VA／FL2VA）
- 程式中沒有 `encoder.mid.*`。如果權重裡有這些 key，輸出就是錯的。
- Downsample 使用對稱的 `padding=1`，可能與官方不同。
- 時間 kernel 以 `sum(axis=2)` 折疊，前提是 causal padding 為 replicate。
- **驗證方法**：列出 VAE safetensors 的所有 key，對照 `comfy/ldm/minimax/vae.py` 的 encoder，再用同一張圖比較 latent 的 cosine 值（目標 > 0.999）。

### 14. 小問題
- cond 噪聲用了和主噪聲相同的 seed（`engine.cpp:714`），因此與主噪聲序列相關。權重只有 0.001，影響小，建議改用獨立序列。
- `saveRgbFramePng` 用截斷而非四捨五入（偏暗約 0.5 LSB）。
- 音訊長度應使用 `round()`（與 #3 一起修）。

---

## 已確認與官方一致（不要改）

**本輪新確認的項目**：
- **LoRA 合併**：adapter 沒有 q/k/v LoRA，所以只合併 to_out／ff.0／ff.2 是對的。沒有 alpha，scale = 1 也對。`ff.net.0.proj` 的兩半對調也正確（官方 `lakonlab_loaders.py` 同樣對 `mlp.fc1` 做 `swap_scale_shift`）。
- **AdaLN bias**：GGUF 的 50 個 block 都有 `adaln_proj.linear.bias`；有 adapter bias 的 4 個 block 用 adapter 覆蓋，做法正確。
- **AdaLN 輸出佈局**：`AdalnProj` 先 `view(M*3, 6*D)` 再 `chunk(6)`，等同 `(modality=3, 6, D)`，與轉換器的 `reshape(3, 6, D)` 一致。tag 的順序 video=0、text=1、audio=2 也一致。
- **SiLU**：pruned（curve）版的 block AdaLN 與 `norm_out` 都是 `apply_silu=False`，DWD norm 則有 SiLU。轉換器全部正確。
- **調變順序**：`norm_out` 為 (shift, scale)，`dwd_norm_out` 為 (scale, shift)，轉換器正確。
- **Final layer**：`proj_out` 為 [96, 5376]，所以 `pdd_steps = 1`，沒有隨步數變化的 PDD head bank。
- **主幹 RoPE 的 `inv_freq`**：GGUF 中的 `rope.inv_freq` 與移植的 `1/10000^(i/16)` 一致（最大相對誤差 6.7e-8）。
- **DWD head 的部分細節**（#2 修正時保留）：
  - 每個區塊的 global rows 為 4 個 register token 加 1 個全零 row
  - `feature_expand` 之後的排列
  - `dwd_norm_out` 使用 t_v = 1/7
  - 顏色還原 `pix·(0.458,0.448,0.45) + (−0.03,−0.088,−0.188)` 後 clamp(−1,1)，再做 `(x+1)/2`
  - Sol QKV 採 interleaved 佈局：`view(heads, 3·dh).chunk(3)`

**先前已確認的項目**：
- **取樣**：純 Euler，`latent += (σ − σ_next) · model_out`，與官方的 `prev = x + (−out)(σ_to − σ)` 等價；不用 CFG；步驟之間不加噪聲；2-step 排程如第 0 節。
- **Timestep**：傳入 t = 1 − σ，範圍 [0,1]，不是 ×1000。對 1025×8 表做 lerp 再接 Linear 的預先計算是精確的。
- **序列順序**：`[text | cond | audio | video]`；影片 patchify 為 `nctrhpwq->nthwcrpq`。
- **VAE latent 正規化**：使用 posterior mean 後做 `(z − mean)/std`，24 個值一致。影像正規化（在 [0,1] 上做 ImageNet mean/std）與官方等價。
- **主幹 RoPE 佈局**：split-half 的 96 維；h/w 依長寬比正規化後乘 32；時間位置以 5/3 為比例累加；cond 的 t = text_len + 5/3 · frame_idx。
- **cond 噪聲增強**：`0.999·z + 0.001·noise`。
- **文字編碼器**：不加 template、不加 BOS/EOS、不 padding；32B 取第 50 層未經 norm 的輸出（4B ClipProj 是它的近似）。

---

## 建議的修正順序與驗證方式

1. **#1 → #3**：先修這兩項，因為它們決定所有張量的形狀。
2. **#4 → #6**：再修調變。#6 在 2-step 下只影響音訊，但改動很小。
3. **#5**：修 tokenizer。
4. **#2**：重寫 DWD。這是 2-step 影片品質的關鍵，工作量也最大。

**驗證方式**：在 PC 上用 ComfyUI 跑 `pi-H3-1_5-DWD.json`（關掉 `BlockSparseAttention`，固定 seed、prompt 與解析度），在以下各階段 dump 張量，再與 MNN CPU FP32 的結果逐一比較 cosine 值：

1. token ids
2. text embeds
3. 第 0 層前的 packed hidden
4. 每一步的 AdaLN mod rows
5. 第 49 層的輸出
6. `dwd_norm_out` 的輸出
7. DWD 的 RGB 結果
8. 音訊 latent
