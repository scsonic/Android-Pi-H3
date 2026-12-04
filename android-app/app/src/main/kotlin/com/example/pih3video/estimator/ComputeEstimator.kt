package com.example.pih3video.estimator

import com.example.pih3video.model.AppSettings
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.QuantMode
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.roundToLong

enum class RamRiskLevel(val label: String) {
    SAFE("8GB / 12GB 皆可"),
    TIGHT("建議 12GB RAM（8GB 邊緣）"),
    HIGH_RISK("需 12GB+ RAM")
}

data class ComputeEstimate(
    val width: Int,
    val height: Int,
    val frames: Int,
    val videoTokens: Int,
    val audioTokens: Int,
    val totalTokens: Int,
    val totalTflops: Double,
    val computeSeconds: Double,
    val ioSeconds: Double,
    val estimatedTotalSeconds: Long,
    val minFreeRamGb: Double,
    val ramRiskLevel: RamRiskLevel
) {
    fun formatDuration(): String {
        val sec = estimatedTotalSeconds.coerceAtLeast(1L)
        val hours = sec / 3600
        val mins = (sec % 3600) / 60
        val remSec = sec % 60
        return when {
            hours > 0 -> "${hours}h ${mins}m"
            mins > 0 -> "${mins}m ${remSec}s"
            else -> "${remSec}s"
        }
    }

    fun formatRam(): String = String.format("≥ %.2f GB RAM", minFreeRamGb)
}

/**
 * Physics-based FLOPs & Minimum Free RAM estimator for
 * pi-H3 (MiniMax-H3 FL2VA Pruned 20B + 2/4-Step DWD + Qwen3-VL-4B).
 */
object ComputeEstimator {
    private const val NUM_LAYERS = 50
    private const val HIDDEN_SIZE = 5376.0
    private const val INNER_DIM = 7168.0         // 56 heads * 128 head_dim
    private const val FFN_DIM = 14336.0
    private const val PARAMS_PER_LAYER = 385_351_680.0 // Attention (154.1M) + SwiGLU FFN (231.2M)
    private const val FPS = 24
    private const val TEMPORAL_DOWNSAMPLE = 4
    private const val SPATIAL_DOWNSAMPLE = 32
    private const val AUDIO_TOKENS_PER_SEC = 40  // 32000 Hz / 800 hop
    private const val DEFAULT_TEXT_TOKENS = 256

    fun estimate(
        mode: GenerationMode,
        megapixel: Double,
        aspectRatio: AspectRatioOption,
        durationSec: Int,
        steps: Int,
        enableAudio: Boolean,
        settings: AppSettings
    ): ComputeEstimate {
        val (w, h) = aspectRatio.resolveDimensions(megapixel)
        val frames = max(4, (durationSec * FPS / 4) * 4)
        val tLat = max(1, frames / TEMPORAL_DOWNSAMPLE)
        val hTok = w / SPATIAL_DOWNSAMPLE
        val wTok = h / SPATIAL_DOWNSAMPLE
        val videoTokens = tLat * hTok * wTok
        val audioTokens = if (enableAudio) durationSec * AUDIO_TOKENS_PER_SEC else 0
        val totalTokens = videoTokens + audioTokens + DEFAULT_TEXT_TOKENS

        // 1. FLOPs calculation (in TFLOPs = 1e12 FLOPs)
        // Linear projections across 50 pruned layers: 2 * (50 * 385.35M) * N per step
        val linearTflopsPerStep = (2.0 * NUM_LAYERS * PARAMS_PER_LAYER * totalTokens) / 1e12
        // Self-Attention QK^T + AV across 50 layers: 4 * 50 * N^2 * inner_dim per step
        val attnTflopsPerStep = (4.0 * NUM_LAYERS * totalTokens.toDouble() * totalTokens.toDouble() * INNER_DIM) / 1e12
        // DWD pixel refiner + Qwen3-VL-4B text encode + optional Video VAE encode overhead
        val dwdAndAuxTflops = 8.0 + (videoTokens / 1000.0) * 1.2 +
            when (mode) {
                GenerationMode.T2VA -> 0.0
                GenerationMode.I2VA -> 2.5
                GenerationMode.FL2VA -> 5.0
            }

        val totalTflops = steps * (linearTflopsPerStep + attnTflopsPerStep) + dwdAndAuxTflops

        // 2. Estimated Time = Compute Time + UFS Layer Streaming I/O Time
        val effectiveTflops = settings.activeEffectiveTflops
        val computeSeconds = totalTflops / effectiveTflops
        // Reading 50 layer shards once per step + DWD + Qwen3-VL-4B (~2.6GB)
        val totalReadGb = steps * settings.quantMode.totalDitGb + 3.5
        val ioSeconds = totalReadGb / settings.ufsReadGBs.coerceAtLeast(0.5)
        val totalSeconds = ceil(computeSeconds + ioSeconds).roundToLong()

        // 3. Minimum Free App RAM (GB) under strict 1-layer streaming + FlashAttention + Chunked FFN
        val layerWeightGb = settings.quantMode.layerWeightGb
        val bytesPerElem = 2.0 // FP16 activations on OpenCL
        val residualGb = (totalTokens * HIDDEN_SIZE * bytesPerElem) / (1024.0 * 1024.0 * 1024.0)
        // Q, K, V + output buffer with tiled FlashAttention (no N^2 score matrix)
        val qkvAttnGb = (3.5 * totalTokens * INNER_DIM * bytesPerElem) / (1024.0 * 1024.0 * 1024.0)
        // Chunked SwiGLU FFN intermediate activation
        val ffnChunkTokens = minOf(totalTokens, settings.ffnChunkSize.coerceAtLeast(512))
        val ffnChunkGb = (2.0 * ffnChunkTokens * FFN_DIM * bytesPerElem) / (1024.0 * 1024.0 * 1024.0)
        // OpenCL driver + MNN RuntimeManager + buffer alignment overhead
        val runtimeOverheadGb = 0.55

        val ditPeakRamGb = layerWeightGb + residualGb + qkvAttnGb + ffnChunkGb + runtimeOverheadGb
        // Text encoder stage (Qwen3-VL-4B INT4 ~2.6GB if loaded whole, or ~1.0GB streamed)
        val minFreeRamGb = max(ditPeakRamGb, if (settings.quantMode == QuantMode.INT4) 1.65 else 2.20)

        val risk = when {
            minFreeRamGb <= 2.35 -> RamRiskLevel.SAFE
            minFreeRamGb <= 3.10 -> RamRiskLevel.TIGHT
            else -> RamRiskLevel.HIGH_RISK
        }

        return ComputeEstimate(
            width = w,
            height = h,
            frames = frames,
            videoTokens = videoTokens,
            audioTokens = audioTokens,
            totalTokens = totalTokens,
            totalTflops = totalTflops,
            computeSeconds = computeSeconds,
            ioSeconds = ioSeconds,
            estimatedTotalSeconds = totalSeconds,
            minFreeRamGb = minFreeRamGb,
            ramRiskLevel = risk
        )
    }
}
