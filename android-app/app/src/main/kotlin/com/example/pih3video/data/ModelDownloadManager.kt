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

enum class HfModelPack(val label: String, val sizeHint: String, val repoUrl: String) {
    ASFT_PIH3_2STEP_DWD(
        "MiniMax-H3 pi-H3 2-Step DWD (.asft, Fastest)",
        "14.5 GB",
        "https://huggingface.co/evankuo/ASFT/resolve/main"
    ),
    ASFT_PIH3_4STEP_DWD(
        "MiniMax-H3 pi-H3 4-Step DWD (.asft, High Quality)",
        "14.5 GB",
        "https://huggingface.co/evankuo/ASFT/resolve/main"
    ),
    ASFT_REF2VA_4STEP_ANYFLOW2(
        "MiniMax-H3 Ref2VA 4-Step AnyFlow2 (.asft)",
        "13.6 GB",
        "https://huggingface.co/evankuo/ASFT/resolve/main"
    ),
    TEXT_ENCODER_4B_CLIPPROJ_V31(
        "Qwen3-VL-4B + ClipProj v3.1 (4B->32B Text Encoder)",
        "2.7 GB",
        "https://huggingface.co/evankuo/ASFT/resolve/main"
    )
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
 * Resumable Hugging Face downloader for self-contained ASFT (Android SafeTensors) v2 models
 * from evankuo/ASFT (CPU + OpenCL + Vulkan + Hexagon NPU unified layer-streaming container).
 */
class ModelDownloadManager {
    companion object {
        const val HF_REPO_ID = "evankuo/ASFT"
        private const val BASE_URL = "https://huggingface.co/$HF_REPO_ID/resolve/main"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var activeJob: Job? = null

    private val _state = MutableStateFlow(ModelDownloadState())
    val state: StateFlow<ModelDownloadState> = _state.asStateFlow()

    /**
     * Build the exact list of (remotePath, localFilename) pairs for self-contained .asft v2 models.
     */
    fun buildManifest(pack: HfModelPack): List<Pair<String, String>> = when (pack) {
        HfModelPack.ASFT_PIH3_2STEP_DWD ->
            listOf("minimax-h3-int4/minimax-h3-pih3-2step-dwd.asft" to "minimax-h3-pih3-2step-dwd.asft")
        HfModelPack.ASFT_PIH3_4STEP_DWD ->
            listOf("minimax-h3-int4/minimax-h3-pih3-4step-dwd.asft" to "minimax-h3-pih3-4step-dwd.asft")
        HfModelPack.ASFT_REF2VA_4STEP_ANYFLOW2 ->
            listOf("minimax-h3-int4/minimax-h3-ref2va-4step-anyflow2.asft" to "minimax-h3-ref2va-4step-anyflow2.asft")
        HfModelPack.TEXT_ENCODER_4B_CLIPPROJ_V31 ->
            listOf(
                "text-encoder-4b-clipproj-v31/qwen3_vl_4b_clipproj_v31_int4.mnn" to "qwen3_vl_4b_clipproj_v31_int4.mnn",
                "text-encoder-4b-clipproj-v31/qwen3_vl_4b_clipproj_v31_int4.mnn.weight" to "qwen3_vl_4b_clipproj_v31_int4.mnn.weight",
                "text-encoder-4b-clipproj-v31/tokenizer.txt" to "tokenizer.txt"
            )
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
                statusMessage = "Connecting to Hugging Face ($HF_REPO_ID)..."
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
                                statusMessage = "Skipped existing ($doneCount/${manifest.size}): $localName"
                            )
                        }
                        continue
                    }

                    val urlStr = "${pack.repoUrl}/$remotePath?download=true"
                    downloadSingleFileResumable(urlStr, finalFile, localName, doneCount, manifest.size)
                    doneCount++
                    _state.update {
                        it.copy(
                            completedFiles = doneCount,
                            currentFilePercent = 100,
                            statusMessage = "Completed $doneCount/${manifest.size}: $localName"
                        )
                    }
                }
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "✅ All ${manifest.size} model files downloaded!",
                        errorMessage = null
                    )
                }
                onFinished()
            } catch (_: CancellationException) {
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "Download paused (resumable on next tap)",
                        errorMessage = null
                    )
                }
            } catch (e: Exception) {
                _state.update {
                    it.copy(
                        isDownloading = false,
                        statusMessage = "Download interrupted (tap again to resume)",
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
                                            statusMessage = "Downloading (${doneCount + 1}/$totalCount): $localName ($pct% • ${String.format("%.1f", speed)} MB/s)"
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
