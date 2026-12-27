package com.example.pih3video.model

import kotlinx.serialization.Serializable
import kotlin.math.roundToInt
import kotlin.math.sqrt

@Serializable
enum class GenerationMode(val label: String, val description: String) {
    T2VA("T2VA", "Text to Video + Audio"),
    I2VA("I2VA", "Image to Video + Audio"),
    FL2VA("FL2VA", "First/Last Frame to Video + Audio")
}

@Serializable
enum class AspectRatioOption(val label: String, val ratioW: Double, val ratioH: Double) {
    LANDSCAPE_16_9("16:9", 16.0, 9.0),
    PORTRAIT_9_16("9:16", 9.0, 16.0),
    SQUARE_1_1("1:1", 1.0, 1.0),
    CLASSIC_4_3("4:3", 4.0, 3.0);

    /**
     * Compute 32-aligned (width, height) closest to target megapixel.
     * MiniMax-H3 spatial compression is 32x (VAE 16x * patch 2x).
     */
    fun resolveDimensions(megapixel: Double): Pair<Int, Int> {
        val targetPixels = (megapixel * 1_000_000.0).coerceAtLeast(65_536.0)
        val rawH = sqrt(targetPixels * ratioH / ratioW)
        val rawW = rawH * (ratioW / ratioH)
        val w = (((rawW / 32.0).roundToInt()).coerceAtLeast(8)) * 32
        val h = (((rawH / 32.0).roundToInt()).coerceAtLeast(8)) * 32
        return w to h
    }
}

@Serializable
enum class QuantMode(val label: String, val layerWeightGb: Double, val totalDitGb: Double) {
    INT4("INT4 (Recommended, ~210 MB/layer)", 0.21, 11.0),
    INT8("INT8 (Higher Precision, ~400 MB/layer)", 0.40, 20.5)
}

@Serializable
enum class BackendMode(val label: String, val mnnForwardType: Int) {
    OPENCL("OpenCL GPU (Recommended)", 3),
    CPU("CPU (Debug Only)", 0)
}

@Serializable
enum class TelaModelVariant(val id: Int, val label: String) {
    PI_H3_4STEP(1, "pi-H3 1.5 (4-Step W4A8)"),
    REF2VA_4STEP(2, "Ref2VA AnyFlow 2.0 (4-Step W4A8)"),
    PI_H3_2STEP(0, "pi-H3 1.5 (2-Step W4A8, Recommended)")
}

@Serializable
enum class TelaComputeBackend(val id: Int, val label: String) {
    HYBRID(2, "Hybrid i8mm + OpenCL (Recommended)"),
    NEON_I8MM(0, "ARM64 NEON i8mm"),
    OPENCL(1, "Adreno OpenCL")
}

@Serializable
enum class TelaAttentionMode(val id: Int, val label: String) {
    SPARK_SAGE(3, "Spark + Sage INT8 + PV-Skip (Recommended)"),
    SAGE_INT8(1, "SageAttention INT8"),
    SPARK_SPARSE(2, "Spark Sparse + PV-Skip"),
    FLASH2(0, "FlashAttention-2")
}

@Serializable
enum class TelaStepCacheMode(val id: Int, val label: String) {
    LITECA(3, "LiteCa TTC (4+ Steps, Recommended)"),
    TAYLORSEER(2, "TaylorSeer (5+ Steps)"),
    TEACACHE(1, "TeaCache (5+ Steps)"),
    OFF(0, "Off")
}

@Serializable
data class GpuPreset(
    val id: String,
    val chipName: String,
    val gpuName: String,
    val peakFp16Tflops: Double,
    val typicalSustainedFactor: Double = 0.55,
    val ufsReadGBs: Double = 3.2
)

object MobileGpuPresets {
    val ALL: List<GpuPreset> = listOf(
        GpuPreset("sd8_elite", "Snapdragon 8 Elite", "Adreno 830", 4.6, 0.58, 4.0),
        GpuPreset("sd8_gen3", "Snapdragon 8 Gen 3", "Adreno 750", 3.6, 0.55, 3.8),
        GpuPreset("sd8_gen2", "Snapdragon 8 Gen 2", "Adreno 740", 2.9, 0.52, 3.2),
        GpuPreset("sd8s_gen3", "Snapdragon 8s Gen 3", "Adreno 735", 2.5, 0.50, 3.0),
        GpuPreset("sd8_gen1", "Snapdragon 8 Gen 1", "Adreno 730", 2.1, 0.45, 2.2),
        GpuPreset("sd7p_gen3", "Snapdragon 7+ Gen 3", "Adreno 732", 2.0, 0.50, 2.8),
        GpuPreset("d9400", "MediaTek Dimensity 9400", "Immortalis-G925 MC12", 4.4, 0.55, 4.0),
        GpuPreset("d9300", "MediaTek Dimensity 9300", "Immortalis-G720 MC12", 4.2, 0.52, 3.8),
        GpuPreset("d9200", "MediaTek Dimensity 9200", "Immortalis-G715 MC11", 2.8, 0.48, 3.2),
        GpuPreset("d8300", "MediaTek Dimensity 8300", "Mali-G615 MC6", 2.1, 0.48, 2.8),
        GpuPreset("exynos_2400", "Samsung Exynos 2400", "Xclipse 940 (RDNA3)", 3.4, 0.50, 3.5),
        GpuPreset("tensor_g4", "Google Tensor G4", "Mali-G715 MC7", 1.9, 0.45, 2.2),
        GpuPreset("tensor_g3", "Google Tensor G3", "Mali-G715 MC7", 1.7, 0.43, 2.0),
        GpuPreset("custom", "Custom GPU", "Custom TFLOPS", 3.0, 0.55, 3.0)
    )

    fun findById(id: String): GpuPreset = ALL.firstOrNull { it.id == id } ?: ALL.first()
}

@Serializable
data class AppSettings(
    val selectedGpuPresetId: String = "sd8_gen2",
    val customTflops: Double = 2.9,
    val sustainedEfficiency: Double = 0.55,
    val ufsReadGBs: Double = 3.5,
    val modelDir: String = "/sdcard/pih3_models",
    val quantMode: QuantMode = QuantMode.INT4,
    val backendMode: BackendMode = BackendMode.OPENCL,
    val ffnChunkSize: Int = 1024,
    val useTelaNativeEngine: Boolean = true,
    val telaVariant: TelaModelVariant = TelaModelVariant.PI_H3_4STEP,
    val telaBackend: TelaComputeBackend = TelaComputeBackend.HYBRID,
    val telaAttention: TelaAttentionMode = TelaAttentionMode.SPARK_SAGE,
    val telaStepCache: TelaStepCacheMode = TelaStepCacheMode.LITECA,
    val enableCodecOpsd: Boolean = true
) {
    val activePeakTflops: Double
        get() = if (selectedGpuPresetId == "custom") {
            customTflops.coerceIn(0.1, 100.0)
        } else {
            MobileGpuPresets.findById(selectedGpuPresetId).peakFp16Tflops
        }

    val activeEffectiveTflops: Double
        get() = (activePeakTflops * sustainedEfficiency.coerceIn(0.15, 1.0)).coerceAtLeast(0.05)
}

@Serializable
enum class TaskStatus(val label: String) {
    QUEUED("Queued"),
    RUNNING("Running"),
    COMPLETED("Completed"),
    FAILED("Failed"),
    CANCELLED("Cancelled")
}

@Serializable
data class VideoTask(
    val id: String,
    val mode: GenerationMode,
    val prompt: String,
    val megapixel: Double,
    val aspectRatio: AspectRatioOption,
    val width: Int,
    val height: Int,
    val durationSec: Int,
    val frames: Int,
    val steps: Int,
    val seed: Int,
    val enableAudio: Boolean,
    val firstFramePath: String? = null,
    val lastFramePath: String? = null,
    val createdAtMs: Long,
    val startedAtMs: Long? = null,
    val completedAtMs: Long? = null,
    val processingDurationMs: Long? = null,
    val status: TaskStatus = TaskStatus.QUEUED,
    val stage: String = "queued",
    val progressPercent: Int = 0,
    val progressMessage: String = "Waiting in queue...",
    val outputMp4Path: String? = null,
    val errorMessage: String? = null,
    val estimatedSeconds: Long = 0L,
    val estimatedMinRamGb: Double = 0.0
)

@Serializable
data class PromptHistoryEntry(
    val id: String,
    val prompt: String,
    val promptHash: String,
    val textBinPath: String,
    val textBinSizeBytes: Long = 0L,
    val mode: GenerationMode,
    val width: Int,
    val height: Int,
    val frames: Int,
    val steps: Int,
    val seed: Int,
    val status: TaskStatus,
    val elapsedMs: Long,
    val cacheHit: Boolean = false,
    val errorMessage: String? = null,
    val timestampMs: Long
) {
    fun formatElapsed(): String {
        val sec = (elapsedMs / 1000L).coerceAtLeast(0L)
        return when {
            sec < 60L -> "${sec}s"
            sec < 3600L -> "${sec / 60L}m ${sec % 60L}s"
            else -> "${sec / 3600L}h ${(sec % 3600L) / 60L}m"
        }
    }
}
