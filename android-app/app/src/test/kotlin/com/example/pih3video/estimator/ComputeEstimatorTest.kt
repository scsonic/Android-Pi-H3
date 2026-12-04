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
    fun estimate_halfMegapixel_5s_2step_matchesExpectedRanges() {
        val settings = AppSettings(
            selectedGpuPresetId = "sd8_elite",
            sustainedEfficiency = 0.55,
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
        assertTrue("Expected ~1800-2100 TFLOPs, got ${est.totalTflops}", est.totalTflops in 1600.0..2300.0)
        assertTrue("Expected min free RAM ~1.8-2.6 GB, got ${est.minFreeRamGb}", est.minFreeRamGb in 1.7..2.7)
        assertTrue("Expected > 600s on mobile GPU, got ${est.estimatedTotalSeconds}", est.estimatedTotalSeconds > 500L)
    }

    @Test
    fun estimate_int8_usesMoreRamThanInt4() {
        val int4 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 0.5, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT4)
        )
        val int8 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 0.5, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT8)
        )
        assertTrue(int8.minFreeRamGb > int4.minFreeRamGb)
    }
}
