package com.example.pih3video.prompt

import com.example.pih3video.model.GenerationMode
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class H3PromptRewriterTest {

    @Test
    fun t2vaRewriteProducesThreeOfficialSections() {
        val out = H3PromptRewriter.rewrite(
            rawPrompt = "A red Ferrari speeding along a coastal highway at sunset",
            mode = GenerationMode.T2VA,
            durationSec = 5,
            enableAudio = true,
            style = H3StylePreset.CINEMATIC,
            camera = H3CameraPreset.TRACKING_FAST
        )
        assertTrue(out.startsWith("integrated_multimodal_description: [Shot 1]"))
        assertTrue(out.contains("overall_soundscape:"))
        assertTrue(out.contains("non_diegetic_music:"))
        assertTrue(out.contains("5.00 seconds"))
    }

    @Test
    fun i2vaRewriteAddsExactFirstFrameHeader() {
        val out = H3PromptRewriter.rewrite(
            rawPrompt = "The kitten tilts its head and bats at sunlit dust",
            mode = GenerationMode.I2VA,
            durationSec = 5,
            enableAudio = true
        )
        assertTrue(out.startsWith("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."))
        assertTrue(out.contains("integrated_multimodal_description: [Shot 1]"))
        assertTrue(out.contains("overall_soundscape:"))
    }

    @Test
    fun fl2vaRewriteAddsExactFirstAndLastFrameHeader() {
        val out = H3PromptRewriter.rewrite(
            rawPrompt = "The cyclist opens an umbrella in the rain",
            mode = GenerationMode.FL2VA,
            durationSec = 5,
            enableAudio = false
        )
        assertTrue(out.startsWith("How the reference pictures align with the target video"))
        assertTrue(out.contains("5.00-second mark"))
        assertTrue(out.contains("overall_soundscape: N/A"))
        assertTrue(out.contains("non_diegetic_music: N/A"))
    }

    @Test
    fun alreadyFormattedPromptIsNotDoubleWrapped() {
        val pre = "integrated_multimodal_description: [Shot 1] Live-action scene.\n\noverall_soundscape: Rain.\n\nnon_diegetic_music: N/A"
        val out = H3PromptRewriter.rewrite(pre, GenerationMode.T2VA, 5, true)
        assertFalse(out.indexOf("integrated_multimodal_description:") != out.lastIndexOf("integrated_multimodal_description:"))
    }
}
