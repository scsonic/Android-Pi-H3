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

        // 16:9 @ 0.5MP -> 960x544 (32-aligned), official 17k+5 -> 124 frames, 37 latents (18,870 video tokens)
        assertEquals(0, est.width % 32)
        assertEquals(0, est.height % 32)
        assertEquals(124, est.frames)
        assertTrue("Expected ~18.9k video tokens, got ${est.videoTokens}", est.videoTokens in 17_500..20_000)
        assertTrue("Expected ~2400-3500 TFLOPs, got ${est.totalTflops}", est.totalTflops in 2300.0..3600.0)
        assertTrue("Expected min free RAM ~2.9-3.6 GB with BF16 CPU + head-chunked Attn, got ${est.minFreeRamGb}", est.minFreeRamGb in 2.9..3.6)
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
        assertEquals(56, est.frames)
        assertTrue("RAM upper bound must cover measured 2.84 GB, got ${est.minFreeRamGb}", est.minFreeRamGb in 2.90..3.60)
        assertTrue("Time estimate for 56f (17 latents) should be realistic, got ${est.estimatedTotalSeconds}", est.estimatedTotalSeconds in 1500L..3500L)
        assertEquals(RamRiskLevel.SAFE, est.ramRiskLevel)
    }

    @Test
    fun estimate_int8_usesMoreRamThanInt4_atHighResolution() {
        val int4 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 1.0, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT4)
        )
        val int8 = ComputeEstimator.estimate(
            GenerationMode.T2VA, 1.0, AspectRatioOption.SQUARE_1_1, 5, 2, true,
            AppSettings(quantMode = QuantMode.INT8)
        )
        assertTrue("Expected INT8 RAM (${int8.minFreeRamGb}) > INT4 RAM (${int4.minFreeRamGb})", int8.minFreeRamGb > int4.minFreeRamGb)
    }
}
