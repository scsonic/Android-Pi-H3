package com.example.pih3video.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import com.example.pih3video.data.HfModelPack
import com.example.pih3video.data.ModelDirStatus
import com.example.pih3video.data.ModelDownloadManager
import com.example.pih3video.data.ModelDownloadState
import com.example.pih3video.data.TaskQueueRepository
import com.example.pih3video.estimator.ComputeEstimate
import com.example.pih3video.estimator.ComputeEstimator
import com.example.pih3video.model.AppSettings
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.PromptHistoryEntry
import com.example.pih3video.model.VideoTask
import com.example.pih3video.prompt.H3CameraPreset
import com.example.pih3video.prompt.H3PromptRewriter
import com.example.pih3video.prompt.H3StylePreset
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.io.File
import java.util.UUID

data class GenerateFormState(
    val mode: GenerationMode = GenerationMode.T2VA,
    val prompt: String = "A cinematic golden-hour drone shot gliding over a misty coastal cliff, gentle ocean waves crashing below.",
    val megapixel: Double = 0.5,
    val aspectRatio: AspectRatioOption = AspectRatioOption.LANDSCAPE_16_9,
    val durationSec: Int = 5,
    val steps: Int = 2,
    val seedText: String = "42",
    val enableAudio: Boolean = true,
    val autoFormatH3: Boolean = true,
    val h3Style: H3StylePreset = H3StylePreset.CINEMATIC,
    val h3Camera: H3CameraPreset = H3CameraPreset.AUTO,
    val firstFramePath: String? = null,
    val lastFramePath: String? = null
)

class PiH3ViewModel(application: Application) : AndroidViewModel(application) {
    private val repository = TaskQueueRepository(application.applicationContext)
    private val downloader = ModelDownloadManager()

    val tasks: StateFlow<List<VideoTask>> = repository.tasks
    val settings: StateFlow<AppSettings> = repository.settings
    val promptHistory: StateFlow<List<PromptHistoryEntry>> = repository.promptHistory
    val downloadState: StateFlow<ModelDownloadState> = downloader.state

    private val _form = MutableStateFlow(GenerateFormState())
    val form: StateFlow<GenerateFormState> = _form.asStateFlow()

    fun updateForm(transform: (GenerateFormState) -> GenerateFormState) {
        _form.update(transform)
    }

    fun currentEstimate(formState: GenerateFormState, appSettings: AppSettings): ComputeEstimate {
        return ComputeEstimator.estimate(
            mode = formState.mode,
            megapixel = formState.megapixel,
            aspectRatio = formState.aspectRatio,
            durationSec = formState.durationSec,
            steps = formState.steps,
            enableAudio = formState.enableAudio,
            settings = appSettings
        )
    }

    fun importImageUriToCache(uri: Uri, prefix: String): String? {
        val ctx = getApplication<Application>()
        return runCatching {
            val cacheDir = File(ctx.cacheDir, "keyframes").apply { mkdirs() }
            val outFile = File(cacheDir, "${prefix}_${UUID.randomUUID().toString().take(8)}.jpg")
            ctx.contentResolver.openInputStream(uri)?.use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
            outFile.absolutePath
        }.getOrNull()
    }

    fun rewriteCurrentPrompt() {
        _form.update { f ->
            val rewritten = H3PromptRewriter.rewrite(
                rawPrompt = f.prompt.ifBlank { "A scenic golden-hour coastal highway view" },
                mode = f.mode,
                durationSec = f.durationSec,
                enableAudio = f.enableAudio,
                style = f.h3Style,
                camera = f.h3Camera
            )
            f.copy(prompt = rewritten)
        }
    }

    fun submitCurrentTask(): VideoTask {
        val f = _form.value
        val seed = f.seedText.toIntOrNull() ?: 42
        val rawPrompt = f.prompt.ifBlank { "A scenic video" }
        val finalPrompt = if (f.autoFormatH3) {
            H3PromptRewriter.rewrite(
                rawPrompt = rawPrompt,
                mode = f.mode,
                durationSec = f.durationSec,
                enableAudio = f.enableAudio,
                style = f.h3Style,
                camera = f.h3Camera
            )
        } else {
            rawPrompt
        }
        return repository.enqueueTask(
            mode = f.mode,
            prompt = finalPrompt,
            megapixel = f.megapixel,
            aspectRatio = f.aspectRatio,
            durationSec = f.durationSec,
            steps = f.steps,
            seed = seed,
            enableAudio = f.enableAudio,
            firstFramePath = if (f.mode != GenerationMode.T2VA) f.firstFramePath else null,
            lastFramePath = if (f.mode == GenerationMode.FL2VA) f.lastFramePath else null
        )
    }

    fun applyHistoryEntry(entry: PromptHistoryEntry) {
        _form.update { f ->
            f.copy(
                mode = entry.mode,
                prompt = entry.prompt,
                seedText = entry.seed.toString()
            )
        }
    }

    fun hasCachedPromptBin(prompt: String): Boolean = repository.hasCachedTextBin(prompt)
    fun deletePromptHistory(entryId: String, deleteCacheFile: Boolean = false) =
        repository.deletePromptHistoryEntry(entryId, deleteCacheFile)

    fun cancelTask(taskId: String) = repository.cancelTask(taskId)
    fun deleteTask(taskId: String) = repository.deleteTask(taskId)
    fun updateSettings(newSettings: AppSettings) = repository.updateSettings(newSettings)
    fun checkModelDir(path: String): ModelDirStatus = repository.checkModelDirectoryStatus(path)
    fun startModelDownload(pack: HfModelPack) {
        val dir = settings.value.modelDir
        downloader.startDownload(pack, dir) { }
    }
    fun cancelModelDownload() = downloader.cancelDownload()
}
