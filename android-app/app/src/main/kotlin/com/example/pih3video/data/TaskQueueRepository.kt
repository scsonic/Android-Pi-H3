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
import com.example.pih3video.engine.TelaNativeEngine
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
                it.copy(status = TaskStatus.QUEUED, progressMessage = "Re-queued...")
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
            progressMessage = "Waiting in queue...",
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
            if (TelaNativeEngine.isNativeLoaded) {
                TelaNativeEngine.nativeCancel()
            }
        }
        updateTask(taskId) {
            it.copy(
                status = TaskStatus.CANCELLED,
                completedAtMs = System.currentTimeMillis(),
                progressMessage = "Cancelled by user"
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
        val asftFiles = dir.listFiles()?.filter { it.isFile && it.name.endsWith(".asft") }.orEmpty()
        val hasPiH3Asft = File(dir, "minimax-h3-pih3-2step-dwd.asft").exists() ||
            File(dir, "minimax-h3-pih3-4step-dwd.asft").exists() ||
            asftFiles.any { it.name.contains("pih3") || it.name.contains("fl2va") }
        val hasRef2vaAsft = File(dir, "minimax-h3-ref2va-4step-anyflow2.asft").exists() ||
            asftFiles.any { it.name.contains("ref2va") }
        val hasAnyAsft = hasPiH3Asft || hasRef2vaAsft || asftFiles.isNotEmpty()
        val ditBlocksFound = if (hasAnyAsft) 50 else 0
        return ModelDirStatus(true, ditBlocksFound, hasPiH3Asft, hasRef2vaAsft, hasRef2vaAsft, hasPiH3Asft)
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
                progressMessage = "Initializing Android MiniMax-H3 W4A8 engine..."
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
                    progressMessage = "ASFT model weights not found",
                    errorMessage = "Could not find *.asft in ${cfg.modelDir}. Open Settings and download MiniMax-H3 .asft directly from evankuo/ASFT."
                )
            }
            return
        }

        if (!TelaNativeEngine.isNativeLoaded) {
            val endMs = System.currentTimeMillis()
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "Failed to load native engine",
                    errorMessage = "libpih3_jni.so failed to load (arm64-v8a device required)."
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
                it.copy(progressMessage = "⚡ Prompt cache (.bin) hit, loading cached text features...")
            }
        }

        val isRef2va = cfg.telaVariant.ordinal == TelaNativeEngine.Variant.REF2VA_4STEP.id
        val preferredAsft = when {
            isRef2va -> File(cfg.modelDir, "minimax-h3-ref2va-4step-anyflow2.asft")
            task.steps <= 2 -> File(cfg.modelDir, "minimax-h3-pih3-2step-dwd.asft")
            else -> File(cfg.modelDir, "minimax-h3-pih3-4step-dwd.asft")
        }
        val ckptFile = if (preferredAsft.exists()) {
            preferredAsft
        } else {
            File(cfg.modelDir).listFiles()?.firstOrNull { it.isFile && it.name.endsWith(".asft") } ?: preferredAsft
        }
        // Self-contained .asft v2 embeds both LoRA/Overlays and SolH3DWDHead
        val adapterPath = ""
        val dwdPath = ""

        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val wakeLock = pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "PiH3Video::InferenceWakeLock")
        val prevPriority = Process.getThreadPriority(Process.myTid())
        val ok = try {
            runCatching { wakeLock?.acquire(4L * 60L * 60L * 1000L) }
            runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_DISPLAY) }
            TelaNativeEngine.nativeRunStreamingDiT(
                checkpointPath = ckptFile.absolutePath,
                adapterPath = adapterPath,
                dwdPath = dwdPath,
                textBinPath = if (cacheHit) cacheBinFile.absolutePath else "",
                condLatentPath = task.firstFramePath ?: "",
                outDir = taskWorkDir.absolutePath,
                variantId = cfg.telaVariant.ordinal,
                backendId = cfg.telaBackend.ordinal,
                attnModeId = cfg.telaAttention.ordinal,
                stepCacheId = cfg.telaStepCache.ordinal,
                enableCodecOpsd = cfg.enableCodecOpsd,
                width = task.width,
                height = task.height,
                frames = task.frames,
                steps = task.steps,
                seed = task.seed,
                progressListener = TelaNativeEngine.ProgressListener { step, totalSteps, layer, totalLayers, message ->
                    val pct = (((step - 1).coerceAtLeast(0) * totalLayers + layer).toFloat() /
                        (totalSteps * totalLayers).coerceAtLeast(1) * 95f).toInt().coerceIn(1, 96)
                    updateTask(task.id) {
                        it.copy(
                            stage = "dit_denoise",
                            progressPercent = pct,
                            progressMessage = message
                        )
                    }
                }
            )
        } finally {
            runCatching { Process.setThreadPriority(prevPriority) }
            runCatching { if (wakeLock?.isHeld == true) wakeLock.release() }
        }

        val currentStatus = _tasks.value.firstOrNull { it.id == task.id }?.status
        if (currentStatus == TaskStatus.CANCELLED) {
            recordPromptHistory(task, promptHash, cacheBinFile, TaskStatus.CANCELLED, System.currentTimeMillis() - startMs, cacheHit, "Cancelled by user")
            return
        }

        if (!ok) {
            val endMs = System.currentTimeMillis()
            val errMsg = "Android MiniMax-H3 W4A8 inference failed. Check logcat and model weight integrity."
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "Tela W4A8 inference failed",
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
                progressMessage = "Muxing H.264 MP4..."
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
            val savedNote = if (galleryUri != null) "Completed (saved MP4 to Movies/PiH3Video)" else "Completed (saved MP4)"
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
            val errMsg = "Output frames not found or MediaCodec muxing failed."
            updateTask(task.id) {
                it.copy(
                    status = TaskStatus.FAILED,
                    completedAtMs = endMs,
                    processingDurationMs = endMs - startMs,
                    progressMessage = "MP4 muxing failed",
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
