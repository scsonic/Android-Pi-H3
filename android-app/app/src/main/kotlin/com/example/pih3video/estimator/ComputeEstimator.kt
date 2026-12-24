package com.example.pih3video.estimator

import com.example.pih3video.model.AppSettings
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.QuantMode
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.roundToLong

enum class RamRiskLevel(val label: String) {
    SAFE("Smooth on 12 GB / Close apps on 8 GB"),
    TIGHT("12 GB RAM recommended (8 GB may OOM)"),
    HIGH_RISK("12–16 GB RAM required")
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
    val ramRiskLevel: RamRiskLevel,
    val textEncoderPeakRamGb: Double = 2.85,
    val ditPeakRamGb: Double = 0.0,
    val dwdPeakRamGb: Double = 0.0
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
 * Hardware-calibrated FLOPs & Minimum Free RAM estimator for
 * pi-H3 1.5 (MiniMax-H3 FL2VA Pruned 20B + 2/4-Step DWD + Qwen3-VL-4B ClipProj v3.1).
 *
 * Calibrated against real on-device Snapdragon 8 Gen 2 (Adreno 740 OpenCL Precision_High)
 * measurements from 256x160 (0.041 MP) up to 832x480 (0.399 MP) across INT4 & INT8.
 */
object ComputeEstimator {
    private const val NUM_LAYERS = 50
    private const val HIDDEN_SIZE = 5376.0
    private const val INNER_DIM = 7168.0             // 56 heads * 128 head_dim
    private const val FFN_DIM = 14336.0
    private const val PARAMS_PER_LAYER = 385_351_680.0 // Attention (154.1M) + SwiGLU FFN (231.2M)
    private const val FPS = 24
    private const val TEMPORAL_DOWNSAMPLE = 4
    private const val SPATIAL_DOWNSAMPLE = 32
    private const val AUDIO_TOKENS_PER_SEC = 40      // 32000 Hz / 800 hop
    private const val DEFAULT_TEXT_TOKENS = 128

    // Measured on-device floor: Qwen3-VL-4B ClipProj v3.1 INT4 running in CPU FP32 (VmHWM = 2.835 GB)
    private const val TEXT_ENCODER_PEAK_RAM_GB = 2.85
    // Safety headroom for Android binder / graphics allocator spikes
    private const val RAM_SAFETY_MARGIN_GB = 0.15
    // MNN OpenCL Precision_High (W4A32 / W8A32 FP32 compute + thermal sustained factor) ratio vs FP16 peak
    private const val OPENCL_FP32_EFFICIENCY_RATIO = 0.175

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
        val actualMp = (w.toDouble() * h.toDouble()) / 1_000_000.0
        // Official MiniMax-H3 frame & latent alignment: F = 17*k + 5, T_lat = ((F - 5) / 17) * 5 + 2 (P0 #1)
        val rawFrames = max(5, durationSec * FPS)
        val rem = (rawFrames - 5) % 17
        val frames = if (rem == 0) rawFrames else (rawFrames + (17 - rem))
        val tLat = if (frames <= 5) 2 else (((frames - 5) / 17) * 5 + 2)
        val hTok = w / SPATIAL_DOWNSAMPLE
        val wTok = h / SPATIAL_DOWNSAMPLE
        val videoTokens = tLat * hTok * wTok
        // Official stereo audio token count: 2 * round(F / 24 * 40) (P0 #3)
        val audioTimeSteps = ((frames.toDouble() / FPS) * AUDIO_TOKENS_PER_SEC).roundToInt().coerceAtLeast(1)
        val audioTokens = if (enableAudio) (2 * audioTimeSteps) else 0
        val totalTokens = videoTokens + audioTokens + DEFAULT_TEXT_TOKENS

        // 1. FLOPs calculation (in TFLOPs = 1e12 FLOPs)
        val linearTflopsPerStep = (2.0 * NUM_LAYERS * PARAMS_PER_LAYER * totalTokens) / 1e12
        val attnTflopsPerStep = (4.0 * NUM_LAYERS * totalTokens.toDouble() * totalTokens.toDouble() * INNER_DIM) / 1e12
        val dwdAndAuxTflops = 6.0 + (videoTokens / 1000.0) * 4.5 +
            when (mode) {
                GenerationMode.T2VA -> 0.0
                GenerationMode.I2VA -> 2.0
                GenerationMode.FL2VA -> 4.0
            }
        val totalTflops = steps * (linearTflopsPerStep + attnTflopsPerStep) + dwdAndAuxTflops

        // 2. Estimated Time = OpenCL FP32 Compute + Layer-Streaming & Graph-Load Overhead
        val openclFp32Tflops = (settings.activeEffectiveTflops * OPENCL_FP32_EFFICIENCY_RATIO).coerceAtLeast(0.05)
        val computeSeconds = totalTflops / openclFp32Tflops
        val ufsScale = (3.2 / settings.ufsReadGBs.coerceAtLeast(0.5)).coerceIn(0.6, 3.0)
        val perStepStreamSec = (if (settings.quantMode == QuantMode.INT4) 46.0 else 102.0) * ufsScale
        val ioSeconds = steps * perStepStreamSec + 12.0
        val totalSeconds = ceil(computeSeconds + ioSeconds).roundToLong()

        // 3. Hardware-Calibrated Peak Free App RAM (GB) across all sequential pipeline stages:
        //    Stage A: Text Encoder (Qwen3-VL-4B ClipProj v3.1 CPU FP32) -> 2.85 GB measured VmHWM
        val textRamGb = TEXT_ENCODER_PEAK_RAM_GB

        //    Stage B: Optional Video VAE Encoder (I2VA / FL2VA) -> measured 1.25–1.67 GB (0.06–0.40 MP)
        val vaeRamGb = when (mode) {
            GenerationMode.T2VA -> 0.0
            GenerationMode.I2VA, GenerationMode.FL2VA -> 1.35 + 0.85 * actualMp
        }

        //    Stage C: DiT 1-Layer Streaming + BF16 CPU Buffers + Head-Chunked OpenCL FP32 FlashAttention
        //    Calibrated against Snapdragon 8 Gen 2 (measured: 960x544 124f = 2.70 GB, 1280x768 120f = 3.16 GB):
        //    CPU hidden/Q/K/V/AttnOut stored in BF16 (2 B/elem), GPU K/V head-chunked (H=8/14 -> <240 MB)
        val layerWeightGb = settings.quantMode.layerWeightGb
        val bf16Bytes = 2.0
        val fp32Bytes = 4.0
        val residualGb = (totalTokens * HIDDEN_SIZE * bf16Bytes) / (1024.0 * 1024.0 * 1024.0)
        val qkvAttnGb = (4.5 * totalTokens * INNER_DIM * bf16Bytes) / (1024.0 * 1024.0 * 1024.0)
        val ffnChunkTokens = minOf(totalTokens, settings.ffnChunkSize.coerceAtLeast(512))
        val ffnChunkGb = (2.0 * ffnChunkTokens * FFN_DIM * fp32Bytes) / (1024.0 * 1024.0 * 1024.0)
        val openclDriverOverheadGb = if (settings.quantMode == QuantMode.INT4) 0.95 else 1.25
        val ditPeakRamGb = layerWeightGb + residualGb + qkvAttnGb + ffnChunkGb + openclDriverOverheadGb

        //    Stage D: 5-Latent Windowed SolH3DWDHead (measured 1.675 GB @ 0.52MP INT8, <60 MB single GPU buffer)
        val dwdWeightGb = 0.61
        val dwdPeakRamGb = dwdWeightGb + 0.40 + 1.3 * actualMp

        val minFreeRamGb = maxOf(textRamGb, vaeRamGb, ditPeakRamGb, dwdPeakRamGb) + RAM_SAFETY_MARGIN_GB

        val risk = when {
            minFreeRamGb <= 3.10 -> RamRiskLevel.SAFE
            minFreeRamGb <= 4.20 -> RamRiskLevel.TIGHT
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
            ramRiskLevel = risk,
            textEncoderPeakRamGb = textRamGb,
            ditPeakRamGb = ditPeakRamGb,
            dwdPeakRamGb = dwdPeakRamGb
        )
    }
}
