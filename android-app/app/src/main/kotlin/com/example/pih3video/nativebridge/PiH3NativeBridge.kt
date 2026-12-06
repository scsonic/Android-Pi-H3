package com.example.pih3video.nativebridge

import android.util.Log

interface PiH3NativeProgressListener {
    fun onProgress(
        stage: String,
        currentStep: Int,
        totalSteps: Int,
        currentLayer: Int,
        totalLayers: Int,
        overallPercent: Int,
        message: String
    )
}

object PiH3NativeBridge {
    private const val TAG = "PiH3NativeBridge"
    var isNativeLoaded: Boolean = false
        private set

    init {
        try {
            System.loadLibrary("MNN")
            System.loadLibrary("MNN_Express")
            System.loadLibrary("MNN_CL")
            System.loadLibrary("MNNOpenCV")
            System.loadLibrary("diffusion")
            System.loadLibrary("pih3_jni")
            isNativeLoaded = true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to load MNN/PiH3 native libraries: ${t.message}", t)
            isNativeLoaded = false
        }
    }

    external fun nativeRunPiH3(
        modelDir: String,
        backendType: Int,
        modeOrdinal: Int,
        prompt: String,
        textBinCachePath: String,
        firstFramePath: String,
        lastFramePath: String,
        outputDir: String,
        width: Int,
        height: Int,
        frames: Int,
        steps: Int,
        seed: Int,
        enableAudio: Boolean,
        ffnChunkSize: Int,
        listener: PiH3NativeProgressListener
    ): Boolean

    external fun nativeCancel()
}
