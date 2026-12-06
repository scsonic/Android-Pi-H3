package com.example.pih3video.data

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class HfModelPack(val label: String, val sizeHint: String) {
    HYBRID_INT4("Hybrid (INT4 DiT + INT8 Aux，推薦)", "~14.2 GB"),
    FULL_INT8("Full INT8 (最高畫質)", "~24.5 GB")
}

data class ModelDownloadState(
    val isDownloading: Boolean = false,
    val pack: HfModelPack? = null,
    val completedFiles: Int = 0,
    val totalFiles: Int = 0,
    val currentFileName: String = "",
    val currentFilePercent: Int = 0,
    val speedMBps: Double = 0.0,
    val statusMessage: String = "",
    val errorMessage: String? = null
)

/**
 * Resumable Hugging Face weight downloader for evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN.
 * Supports HTTP Range resume (.part -> atomic rename), automatic redirect following (HF LFS CDN),
 * and skipping files that are already present in the target directory.
 */
class ModelDownloadManager {
    companion object {
        const val HF_REPO_ID = "evankuo/MiniMax-H3-pi-H3-1.5-2Step-DWD-MNN"
        private const val BASE_URL = "https://huggingface.co/$HF_REPO_ID/resolve/main"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var activeJob: Job? = null

    private val _state = MutableStateFlow(ModelDownloadState())
    val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

    /**
     * Build the exact list of (remotePath, localFilename) pairs required by PiH3Diffusion.
     */
    fun buildManifest(pack: HfModelPack): List<Pair<String, String>> {
        val list = mutableListOf<Pair<String, String>>()
        // 1. Common files (exact P0-aligned pack)
        listOf(
            "common/adaln_t_table.bin",
            "common/attn_tile.mnn",
            "common/dit_in_proj.mnn",
            "common/dwd_attn_tile.mnn",
            "common/dwd_register_tokens.bin",
            "common/qwen_bpe_merges.txt",
            "common/qwen_special_tokens.txt",
            "common/tokenizer.txt",
            "common/video_vae_encoder.mnn"
        ).forEach { r -> list.add(r to r.substringAfterLast('/')) }

        // 2. Unified Qwen3-VL-4B ClipProj v3.1 INT4 text encoder
        list.add("text_encoder/qwen3_vl_4b_clipproj_v31_int4.mnn" to "qwen3_vl_4b_clipproj_v31_int4.mnn")
        list.add("text_encoder/qwen3_vl_4b_clipproj_v31_int4.mnn.weight" to "qwen3_vl_4b_clipproj_v31_int4.mnn.weight")

        // 3. INT8 Auxiliary modules (5-latent windowed SolH3DWDHead + TokenRefiner + OutProj t=0 & t=0.4)
        listOf(
            "int8/dit_out_proj_int8.mnn",
            "int8/dit_out_proj_t04_int8.mnn",
            "int8/dwd_in_int8.mnn",
            "int8/dwd_out_first_int8.mnn",
            "int8/dwd_out_rest_int8.mnn",
            "int8/token_refiner_int8.mnn",
            "int8/token_refiner_int8.mnn.weight"
        ).forEach { r -> list.add(r to r.substringAfterLast('/')) }
        for (i in 0 until 8) {
            list.add("int8/dwd_block_${i}_qkv_int8.mnn" to "dwd_block_${i}_qkv_int8.mnn")
            list.add("int8/dwd_block_${i}_ffn_int8.mnn" to "dwd_block_${i}_ffn_int8.mnn")
        }

        // 4. 50-layer DiT blocks (INT4 for Hybrid, INT8 for Full INT8)
        val ditFolder = if (pack == HfModelPack.HYBRID_INT4) "int4" else "int8"
        val ditTag = if (pack == HfModelPack.HYBRID_INT4) "int4" else "int8"
        for (layer in 0 until 50) {
            val idx = "%02d".format(layer)
            val qkv = "dit_block_${idx}_qkv_${ditTag}.mnn"
            val ffn = "dit_block_${idx}_ffn_${ditTag}.mnn"
            list.add("$ditFolder/$qkv" to qkv)
            list.add("$ditFolder/$ffn" to ffn)
        }
        return list
    }

    fun startDownload(pack: HfModelPack, targetDirPath: String, onFinished: () -> Unit) {
        if (_state.value.isDownloading) return
        val manifest = buildManifest(pack)
        val targetDir = File(targetDirPath).apply { mkdirs() }

        activeJob = scope.launch {
            _state.value = ModelDownloadState(
                isDownloading = true,
                pack = pack,
                completedFiles = 0,
                totalFiles = manifest.size,
                statusMessage = "正在連線 Hugging Face ($HF_REPO_ID)..."
            )
            try {
                var doneCount = 0
                for ((remotePath, localName) in manifest) {
                    if (!isActive) throw CancellationException()
                    val finalFile = File(targetDir, localName)
                    if (finalFile.exists() && finalFile.length() > 0L) {
                        doneCount++
                        _state.update {
                            it.copy(
                                completedFiles = doneCount,
                                currentFileName = localName,
                                currentFilePercent = 100,
                                statusMessage = "已存在略過 ($doneCount/${manifest.size}): $localName"
                            )
                        }
                        continue
                    }

                    val urlStr = "$BASE_URL/$remotePath?download=true"
                    downloadSingleFileResumable(urlStr, finalFile, localName, doneCount, manifest.size)
                    doneCount++
                    _state.update {
                        it.copy(
                            completedFiles = doneCount,
                            currentFilePercent = 100,
                            statusMessage = "已完成 $doneCount/${manifest.size}: $localName"
                        )
                    }
                }
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "✅ 全部 ${manifest.size} 個模型檔已下載完成！",
                        errorMessage = null
                    )
                }
                onFinished()
            } catch (_: CancellationException) {
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "已暫停下載（下次點擊可自動續傳）",
                        errorMessage = null
                    )
                }
            } catch (e: Exception) {
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "下載中斷（可重新點擊自動續傳）",
                        errorMessage = e.message ?: e.javaClass.simpleName
                    )
                }
            }
        }
    }

    fun cancelDownload() {
        activeJob?.cancel()
        activeJob = null
    }

    private fun openWithRedirects(urlStr: String, rangeStart: Long): HttpURLConnection {
        var currentUrl = urlStr
        repeat(8) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "Android-Pi-H3/0.2.0")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in 300..399) {
                val loc = conn.getHeaderField("Location") ?: throw IllegalStateException("Redirect missing Location")
                conn.disconnect()
                currentUrl = URL(URL(currentUrl), loc).toString()
            } else {
                return conn
            }
        }
        throw IllegalStateException("Too many HTTP redirects for $urlStr")
    }

    private fun downloadSingleFileResumable(
        urlStr: String,
        finalFile: File,
        localName: String,
        doneCount: Int,
        totalCount: Int
    ) {
        val partFile = File(finalFile.parentFile, "${finalFile.name}.part")
        var lastError: Exception? = null
        repeat(3) { attempt ->
            try {
                val existing = if (partFile.exists()) partFile.length() else 0L
                val conn = openWithRedirects(urlStr, existing)
                try {
                    val code = conn.responseCode
                    val append = (code == HttpURLConnection.HTTP_PARTIAL && existing > 0L)
                    if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
                        if (code == 416 && existing > 0L) {
                            partFile.delete()
                            throw IllegalStateException("Range 416 reset for $localName")
                        }
                        throw IllegalStateException("HTTP $code for $localName")
                    }
                    val contentLen = conn.contentLengthLong
                    val totalBytes = if (contentLen > 0L) (if (append) existing + contentLen else contentLen) else -1L
                    var downloaded = if (append) existing else 0L
                    var lastTickMs = System.currentTimeMillis()
                    var lastTickBytes = downloaded

                    conn.inputStream.use { input ->
                        FileOutputStream(partFile, append).use { output ->
                            val buf = ByteArray(64 * 1024)
                            while (true) {
                                val read = input.read(buf)
                                if (read <= 0) break
                                output.write(buf, 0, read)
                                downloaded += read
                                val now = System.currentTimeMillis()
                                if (now - lastTickMs >= 400L) {
                                    val dtSec = (now - lastTickMs) / 1000.0
                                    val speed = ((downloaded - lastTickBytes) / (1024.0 * 1024.0)) / dtSec.coerceAtLeast(0.05)
                                    val pct = if (totalBytes > 0L) ((downloaded * 100L) / totalBytes).toInt().coerceIn(0, 99) else 0
                                    _state.update {
                                        it.copy(
                                            currentFileName = localName,
                                            currentFilePercent = pct,
                                            speedMBps = speed,
                                            statusMessage = "下載中 (${doneCount + 1}/$totalCount): $localName ($pct% • ${String.format("%.1f", speed)} MB/s)"
                                        )
                                    }
                                    lastTickMs = now
                                    lastTickBytes = downloaded
                                }
                            }
                        }
                    }
                    if (!partFile.renameTo(finalFile)) {
                        partFile.copyTo(finalFile, overwrite = true)
                        partFile.delete()
                    }
                    return
                } finally {
                    conn.disconnect()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                lastError = e
                if (attempt < 2) Thread.sleep(1500L * (attempt + 1))
            }
        }
        throw lastError ?: IllegalStateException("Failed to download $localName")
    }
}
