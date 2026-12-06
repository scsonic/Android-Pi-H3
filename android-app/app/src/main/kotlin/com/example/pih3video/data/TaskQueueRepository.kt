package com.example.pih3video.data

import android.content.Context
import android.os.PowerManager
import android.os.Process
import com.example.pih3video.estimator.ComputeEstimator
import com.example.pih3video.media.VideoMp4Muxer
import com.example.pih3video.model.AppSettings
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.PromptHistoryEntry
import com.example.pih3video.model.TaskStatus
import com.example.pih3video.model.VideoTask
import com.example.pih3video.nativebridge.PiH3NativeBridge
import com.example.pih3video.nativebridge.PiH3NativeProgressListener
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.security.MessageDigest
import java.util.UUID

class TaskQueueRepository(private val context: Context) {

    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val queueMutex = Mutex()

    private val tasksFile = File(context.filesDir, "pih3_tasks.json")
    private val settingsFile = File(context.filesDir, "pih3_settings.json")
    private val historyFile = File(context.filesDir, "pih3_prompt_history.json")
    private val outputsRoot = File(context.getExternalFilesDir(null) ?: context.filesDir, "outputs").apply { mkdirs() }
    private val promptCacheDir = File(context.getExternalFilesDir(null) ?: context.filesDir, "prompt_cache").apply { mkdirs() }

    private val _tasks = MutableStateFlow<List<VideoTask>>(loadTasks())
    val tasks: StateFlow<List<VideoTask>> = _tasks.asStateFlow()

    private val _settings = MutableStateFlow(loadSettings())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private val _promptHistory = MutableStateFlow<List<PromptHistoryEntry>>(loadPromptHistory())
    val promptHistory: StateFlow<List<PromptHistoryEntry>> = _promptHistory.asStateFlow()

    init {
        // Recover any tasks that were RUNNING when app was killed
        val recovered = _tasks.value.map {
            if (it.status == TaskStatus.RUNNING) {
                it.copy(status = TaskStatus.QUEUED, progressMessage = "重新排入佇列...")
            } else it
        }
        if (recovered != _tasks.value) {
            _tasks.value = recovered
            persistTasks()
        }
        triggerQueueProcessing()
    }

    fun updateSettings(newSettings: AppSettings) {
        _settings.value = newSettings
        runCatching { settingsFile.writeText(json.encodeToString(newSettings)) }
    }

    fun enqueueTask(
        mode: GenerationMode,
        prompt: String,
        megapixel: Double,
        aspectRatio: AspectRatioOption,
        durationSec: Int,
        steps: Int,
        seed: Int,
        enableAudio: Boolean,
        firstFramePath: String?,
        lastFramePath: String?
    ): VideoTask {
        val cfg = _settings.value
        val est = ComputeEstimator.estimate(
            mode = mode,
            megapixel = megapixel,
            aspectRatio = aspectRatio,
            durationSec = durationSec,
            steps = steps,
            enableAudio = enableAudio,
            settings = cfg
        )
        val task = VideoTask(
            id = UUID.randomUUID().toString().take(8),
            mode = mode,
            prompt = prompt.trim(),
            megapixel = megapixel,
            aspectRatio = aspectRatio,
            width = est.width,
            height = est.height,
            durationSec = durationSec,
            frames = est.frames,
            steps = steps,
            seed = seed,
            enableAudio = enableAudio,
            firstFramePath = firstFramePath,
            lastFramePath = lastFramePath,
            createdAtMs = System.currentTimeMillis(),
            status = TaskStatus.QUEUED,
            stage = "queued",
            progressPercent = 0,
            progressMessage = "排隊等待執行...",
            estimatedSeconds = est.estimatedTotalSeconds,
            estimatedMinRamGb = est.minFreeRamGb
        )
        _tasks.update { listOf(task) + it }
        persistTasks()
        triggerQueueProcessing()
        return task
    }

    fun cancelTask(taskId: String) {
        val target = _tasks.value.firstOrNull { it.id == taskId } ?: return
        if (target.status == TaskStatus.RUNNING) {
            if (PiH3NativeBridge.isNativeLoaded) {
                PiH3NativeBridge.nativeCancel()
            }
        }
        updateTask(taskId) {
            it.copy(
                status = TaskStatus.CANCELLED,
                completedAtMs = System.currentTimeMillis(),
                progressMessage = "已由使用者取消"
            )
        }
    }

    fun deleteTask(taskId: String) {
        val target = _tasks.value.firstOrNull { it.id == taskId }
        if (target?.status == TaskStatus.RUNNING) {
            cancelTask(taskId)
        }
        target?.outputMp4Path?.let { runCatching { File(it).delete() } }
        _tasks.update { list -> list.filterNot { it.id == taskId } }
        persistTasks()
    }

    fun checkModelDirectoryStatus(dirPath: String): ModelDirStatus {
        val dir = File(dirPath)
        if (!dir.exists() || !dir.isDirectory) {
            return ModelDirStatus(false, 0, false, false, false, false)
        }
        val ditBlocksFound = (0 until 50).count { idx ->
            val fq4 = File(dir, "dit_block_%02d_qkv_int4.mnn".format(idx))
            val fq8 = File(dir, "dit_block_%02d_qkv_int8.mnn".format(idx))
            val f4 = File(dir, "dit_block_%02d_int4.mnn".format(idx))
            val f8 = File(dir, "dit_block_%02d_int8.mnn".format(idx))
            fq4.exists() || fq8.exists() || f4.exists() || f8.exists()
        }
        val hasDwd = File(dir, "dwd_in_int8.mnn").exists() ||
            File(dir, "dwd_refiner_int8.mnn").exists() ||
            File(dir, "dwd_refiner_int4.mnn").exists() ||
            File(dir, "dwd_refiner.mnn").exists()
        val hasQwen = File(dir, "qwen3_vl_4b_clipproj_v31_int4.mnn").exists() ||
            File(dir, "qwen3_vl_4b/llm.mnn").exists() ||
            File(dir, "qwen3_vl_4b_int4.mnn").exists()
        val hasVaeEnc = File(dir, "video_vae_encoder_int4.mnn").exists() ||
            File(dir, "video_vae_encoder.mnn").exists()
        val hasAudioVae = File(dir, "audio_vae_decoder_int4.mnn").exists() ||
            File(dir, "audio_vae_decoder.mnn").exists()
        return ModelDirStatus(true, ditBlocksFound, hasDwd, hasQwen, hasVaeEnc, hasAudioVae)
    }

    private fun triggerQueueProcessing() {
        scope.launch {
            queueMutex.withLock {
                while (true) {
                    // FIFO: oldest QUEUED task first
                    val next = _tasks.value
                        .filter { it.status == TaskStatus.QUEUED }
                        .minByOrNull { it.createdAtMs } ?: break
                    executeTask(next)
                }
            }
        }
    }

    private fun executeTask(task: VideoTask) {
        val startMs = System.currentTimeMillis()
        updateTask(task.id) {
            it.copy(
                status = TaskStatus.RUNNING,
                startedAtMs = startMs,
                stage = "init",
                progressPercent = 1,
                progressMessage = "正在初始化 MNN OpenCL 分層引擎..."
            )
        }

        val cfg = _settings.value
        val modelStatus = checkModelDirectoryStatus(cfg.modelDir)
        if (!modelStatus.dirExists || modelStatus.ditBlocksFound == 0) {
            val endMs = System.currentTimeMillis()
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "找不到 MNN 模型權重",
                    errorMessage = "在 ${cfg.modelDir} 找不到 dit_block_00_int4.mnn 等分層權重檔，請先使用 converter/ 或 Colab 轉換並複製到手機。"
                )
            }
            return
        }

        if (!PiH3NativeBridge.isNativeLoaded) {
            val endMs = System.currentTimeMillis()
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "Native 引擎載入失敗",
                    errorMessage = "libMNN.so / libpih3_jni.so 未載入（請確認裝置為 arm64-v8a）。"
                )
            }
            return
        }

        val taskWorkDir = File(outputsRoot, "task_${task.id}").apply { mkdirs() }
        val outMp4 = File(outputsRoot, "pih3_${task.mode.name.lowercase()}_${task.id}.mp4")
        val promptHash = computePromptHash(task.prompt)
        val cacheBinFile = File(promptCacheDir, "prompt_${promptHash}.bin")
        val cacheHit = cacheBinFile.exists() && cacheBinFile.length() > 8L
        if (cacheHit) {
            updateTask(task.id) {
                it.copy(progressMessage = "⚡ 命中 Prompt 快取 (.bin)，略過 Text Encoder...")
            }
        }

        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val wakeLock = pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "PiH3Video::InferenceWakeLock")
        val prevPriority = Process.getThreadPriority(Process.myTid())
        val ok = try {
            runCatching { wakeLock?.acquire(4L * 60L * 60L * 1000L) }
            runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY) }
            PiH3NativeBridge.nativeRunPiH3(
                modelDir = cfg.modelDir,
                backendType = cfg.backendMode.mnnForwardType,
                modeOrdinal = task.mode.ordinal,
                prompt = task.prompt,
                textBinCachePath = cacheBinFile.absolutePath,
                firstFramePath = task.firstFramePath ?: "",
                lastFramePath = task.lastFramePath ?: "",
                outputDir = taskWorkDir.absolutePath,
                width = task.width,
                height = task.height,
                frames = task.frames,
                steps = task.steps,
                seed = task.seed,
                enableAudio = task.enableAudio,
                ffnChunkSize = cfg.ffnChunkSize,
                listener = object : PiH3NativeProgressListener {
                    override fun onProgress(
                        stage: String,
                        currentStep: Int,
                        totalSteps: Int,
                        currentLayer: Int,
                        totalLayers: Int,
                        overallPercent: Int,
                        message: String
                    ) {
                        updateTask(task.id) {
                            it.copy(
                                stage = stage,
                                progressPercent = overallPercent.coerceIn(0, 97),
                                progressMessage = message
                            )
                        }
                    }
                }
            )
        } finally {
            runCatching { Process.setThreadPriority(prevPriority) }
            runCatching { if (wakeLock?.isHeld == true) wakeLock.release() }
        }

        val currentStatus = _tasks.value.firstOrNull { it.id == task.id }?.status
        if (currentStatus == TaskStatus.CANCELLED) {
            recordPromptHistory(task, promptHash, cacheBinFile, TaskStatus.CANCELLED, System.currentTimeMillis() - startMs, cacheHit, "使用者取消")
            return
        }

        if (!ok) {
            val endMs = System.currentTimeMillis()
            val errMsg = "原生 PiH3Diffusion 推論回傳錯誤，請檢查 logcat 與模型權重完整性。"
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "MNN 推論中止或失敗",
                    errorMessage = errMsg
                )
            }
            recordPromptHistory(task, promptHash, cacheBinFile, TaskStatus.FAILED, endMs - startMs, cacheHit, errMsg)
            return
        }

        updateTask(task.id) {
            it.copy(
                stage = "mux_mp4",
                progressPercent = 98,
                progressMessage = "正在封裝 H.264 MP4..."
            )
        }

        val muxOk = VideoMp4Muxer.muxFramesToMp4(
            framesDir = taskWorkDir,
            outputMp4 = outMp4,
            width = task.width,
            height = task.height,
            fps = 24
        )
        val endMs = System.currentTimeMillis()
        if (muxOk) {
            // Export MP4 to public Movies/PiH3Video/ Gallery folder and remove temporary PNG frames
            val galleryUri = VideoMp4Muxer.exportMp4ToGallery(context, outMp4, outMp4.name)
            runCatching { taskWorkDir.deleteRecursively() }
            val savedNote = if (galleryUri != null) "生成完成（已存為 MP4 並匯出至相簿 Movies/PiH3Video）" else "生成完成（已存為 MP4）"
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.COMPLETED,
                    stage = "done",
                    progressPercent = 100,
                    progressMessage = savedNote,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    outputMp4Path = outMp4.absolutePath
                )
            }
            recordPromptHistory(task, promptHash, cacheBinFile, TaskStatus.COMPLETED, endMs - startMs, cacheHit, null)
        } else {
            val errMsg = "找不到輸出影格或 MediaCodec 編碼失敗。"
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "MP4 封裝失敗",
                    errorMessage = errMsg
                )
            }
            recordPromptHistory(task, promptHash, cacheBinFile, TaskStatus.FAILED, endMs - startMs, cacheHit, errMsg)
        }
    }

    fun deletePromptHistoryEntry(entryId: String, deleteCacheFile: Boolean = false) {
        val target = _promptHistory.value.firstOrNull { it.id == entryId }
        _promptHistory.update { list -> list.filterNot { it.id == entryId } }
        persistPromptHistory()
        if (deleteCacheFile && target != null) {
            val stillReferenced = _promptHistory.value.any { it.promptHash == target.promptHash }
            if (!stillReferenced) {
                runCatching { File(target.textBinPath).delete() }
            }
        }
    }

    fun hasCachedTextBin(prompt: String): Boolean {
        val f = File(promptCacheDir, "prompt_${computePromptHash(prompt.trim())}.bin")
        return f.exists() && f.length() > 8L
    }

    private fun computePromptHash(prompt: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(prompt.trim().toByteArray(Charsets.UTF_8))
        return digest.take(8).joinToString("") { "%02x".format(it) }
    }

    private fun recordPromptHistory(
        task: VideoTask,
        promptHash: String,
        cacheBinFile: File,
        status: TaskStatus,
        elapsedMs: Long,
        cacheHit: Boolean,
        errorMessage: String?
    ) {
        val entry = PromptHistoryEntry(
            id = UUID.randomUUID().toString().take(8),
            prompt = task.prompt,
            promptHash = promptHash,
            textBinPath = cacheBinFile.absolutePath,
            textBinSizeBytes = if (cacheBinFile.exists()) cacheBinFile.length() else 0L,
            mode = task.mode,
            width = task.width,
            height = task.height,
            frames = task.frames,
            steps = task.steps,
            seed = task.seed,
            status = status,
            elapsedMs = elapsedMs,
            cacheHit = cacheHit,
            errorMessage = errorMessage,
            timestampMs = System.currentTimeMillis()
        )
        _promptHistory.update { list -> (listOf(entry) + list).take(100) }
        persistPromptHistory()
    }

    private fun persistPromptHistory() {
        runCatching { historyFile.writeText(json.encodeToString(_promptHistory.value)) }
    }

    private fun loadPromptHistory(): List<PromptHistoryEntry> {
        if (!historyFile.exists()) return emptyList()
        return runCatching { json.decodeFromString<List<PromptHistoryEntry>>(historyFile.readText()) }.getOrDefault(emptyList())
    }

    private fun updateTask(taskId: String, transform: (VideoTask) -> VideoTask) {
        _tasks.update { list -> list.map { if (it.id == taskId) transform(it) else it } }
        persistTasks()
    }

    private fun persistTasks() {
        runCatching { tasksFile.writeText(json.encodeToString(_tasks.value)) }
    }

    private fun loadTasks(): List<VideoTask> {
        if (!tasksFile.exists()) return emptyList()
        return runCatching { json.decodeFromString<List<VideoTask>>(tasksFile.readText()) }.getOrDefault(emptyList())
    }

    private fun loadSettings(): AppSettings {
        if (!settingsFile.exists()) return AppSettings()
        return runCatching { json.decodeFromString<AppSettings>(settingsFile.readText()) }.getOrDefault(AppSettings())
    }
}

data class ModelDirStatus(
    val dirExists: Boolean,
    val ditBlocksFound: Int,
    val hasDwdRefiner: Boolean,
    val hasQwenTextEncoder: Boolean,
    val hasVideoVaeEncoder: Boolean,
    val hasAudioVaeDecoder: Boolean
)
