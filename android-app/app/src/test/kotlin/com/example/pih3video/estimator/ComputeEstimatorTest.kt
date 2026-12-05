package com.example.pih3video.estimator

import com.example.pih3video.model.AppSettings
import com.example.pih3video.model.AspectRatioOption
import com.example.pih3video.model.GenerationMode
import com.example.pih3video.model.QuantMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ComputeEstimatorTest {

    @Test
    fun estimate_halfMegapixel_5s_2step_matchesCalibratedRanges() {
        val settings = AppSettings(
            selectedGpuPresetId = "sd8_elite",
            sustainedEfficiency = 0.58,
            ufsReadGBs = 4.0,
            quantMode = QuantMode.INT4,
            ffnChunkSize = 2048
        )
        val est = ComputeEstimator.estimate(
            mode = GenerationMode.FL2VA,
            megapixel = 0.5,
            aspectRatio = AspectRatioOption.LANDSCAPE_16_9,
            durationSec = 5,
            steps = 2,
            enableAudio = true,
            settings = settings
        )

        // 16:9 @ 0.5MP -> 960x544 (32-aligned)
        assertEquals(0, est.width % 32)
        assertEquals(0, est.height % 32)
        assertEquals(120, est.frames)
        assertTrue("Expected ~15k video tokens, got ${est.videoTokens}", est.videoTokens in 14_000..16_500)
        assertTrue("Expected ~1700-2300 TFLOPs, got ${est.totalTflops}", est.totalTflops in 1600.0..2350.0)
        // Calibrated FP32 OpenCL peak RAM at 0.52MP 5s INT4 (measured 4.39 GB on SD 8 Gen 2)
        assertTrue("Expected min free RAM ~4.2-5.2 GB, got ${est.minFreeRamGb}", est.minFreeRamGb in 4.2..5.2)
        assertTrue("Expected > 3000s on mobile GPU, got ${est.estimatedTotalSeconds}", est.estimatedTotalSeconds > 3000L)
    }

    @Test
    fun estimate_sd8Gen2_832x480_2s_matchesMeasuredDeviceProfile() {
        val sd8Gen2 = AppSettings(
            selectedGpuPresetId = "sd8_gen2",
            sustainedEfficiency = 0.52,
            ufsReadGBs = 3.2,
            quantMode = QuantMode.INT4,
            ffnChunkSize = 2048
        )
        // 0.40 MP @ 16:9 -> 832x480 (measured: 1532s, 2.84 GB peak RAM)
        val est = ComputeEstimator.estimate(
            mode = GenerationMode.I2VA,
            megapixel = 0.40,
            aspectRatio = AspectRatioOption.LANDSCAPE_16_9,
            durationSec = 2,
            steps = 2,
            enableAudio = true,
            settings = sd8Gen2
        )
        assertTrue("RAM upper bound must cover measured 2.84 GB, got ${est.minFreeRamGb}", est.minFreeRamGb in 2.90..3.50)
        assertTrue("Time estimate should be within ~25% of measured 1532s, got ${est.estimatedTotalSeconds}", est.estimatedTotalSeconds in 1250L..2000L)
        assertEquals(RamRiskLevel.SAFE, est.ramRiskLevel)
    }

    @Test
    fun estimate_int8_usesMoreRamThanInt4_atHighResolution() {
        val int4 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 0.5, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT4)
        )
        val int8 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 0.5, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT8)
        )
        assertTrue("Expected INT8 RAM (${int8.minFreeRamGb}) > INT4 RAM (${int4.minFreeRamGb})", int8.minFreeRamGb > int4.minFreeRamGb)
    }
}
