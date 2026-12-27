package com.example.pih3video.engine

import android.util.Log

/**
 * JNI bridge to the bare-metal Tela-compatible PiH3-Native C++20 engine
 * (ARM64 NEON i8mm/SDOT + Qualcomm Adreno OpenCL, W4A8 GEMM + Fused Dual-SwiGLU,
 * FlashAttention-2, SageAttention INT8, Spark Sparse + Sparge PV-Skip,
 * TeaCache, TaylorSeer, CodecOPSD PCRG, RingFeeder layer streaming, and SolH3DWDHead).
 */
object TelaNativeEngine {
    private const val TAG = "TelaNativeEngine"

    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        try {
            System.loadLibrary("pih3_jni")
            isNativeLoaded = true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to load libpih3_jni.so: ${t.message}", t)
            isNativeLoaded = false
        }
    }

    enum class Variant(val id: Int, val label: String) {
        PI_H3_2STEP(0, "pi-H3 1.5 (2-Step W4A8 + DWD)"),
        PI_H3_4STEP(1, "pi-H3 1.5 (4-Step W4A8 + DWD)"),
        REF2VA_4STEP(2, "MiniMax-H3 Ref2VA (4-Step W4A8)"),
    }

    enum class Backend(val id: Int, val label: String) {
        NEON_I8MM(0, "ARM64 NEON i8mm/SDOT"),
        OPENCL(1, "Adreno OpenCL"),
        HYBRID(2, "Hybrid CPU+GPU"),
    }

    enum class AttentionMode(val id: Int, val label: String) {
        FLASH2(0, "FlashAttention-2"),
        SAGE_INT8(1, "SageAttention INT8"),
        SPARK_SPARSE(2, "Spark Sparse + PV-Skip"),
        SPARK_SAGE(3, "Spark + Sage INT8 + PV-Skip"),
    }

    enum class StepCache(val id: Int, val label: String) {
        OFF(0, "Off"),
        TEACACHE(1, "TeaCache (5+ Steps)"),
        TAYLORSEER(2, "TaylorSeer (5+ Steps)"),
        LITECA(3, "LiteCa TTC (4+ Steps)"),
    }

    fun interface ProgressListener {
        fun onProgress(step: Int, totalSteps: Int, layer: Int, totalLayers: Int, message: String)
    }

    external fun nativeCancel()

    external fun nativeHardwareSummary(): String

    external fun nativeRunStreamingDiT(
        checkpointPath: String,
        adapterPath: String,
        dwdPath: String,
        textBinPath: String,
        condLatentPath: String,
        outDir: String,
        variantId: Int,
        backendId: Int,
        attnModeId: Int,
        stepCacheId: Int,
        enableCodecOpsd: Boolean,
        width: Int,
        height: Int,
        frames: Int,
        steps: Int,
        seed: Int,
        progressListener: ProgressListener?,
    ): Boolean
}
