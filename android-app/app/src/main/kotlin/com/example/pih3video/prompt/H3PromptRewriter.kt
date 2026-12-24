package com.example.pih3video.prompt

import com.example.pih3video.model.GenerationMode
import java.util.Locale

enum class H3StylePreset(val label: String, val openingTag: String) {
    CINEMATIC("Cinematic", "Live-action, cinematic"),
    ANIME_2D("2D Anime", "2D-animated, detailed hand-painted anime film style"),
    MACRO_COMMERCIAL("Macro Ad", "Live-action, macro commercial close-up"),
    DOCUMENTARY("Documentary", "Live-action, natural documentary cinematography"),
    VINTAGE_FILM("35mm Film", "Live-action, 35mm vintage film aesthetic")
}

enum class H3CameraPreset(val label: String, val clause: String) {
    AUTO("Auto Track", "a smooth tracking shot follows the main subject with natural motion"),
    PUSH_IN_SLOW("Slow Push-In", "the camera pushes in with small amplitude at slow speed toward the subject"),
    TRACKING_FAST("Fast Track", "a low-angle tracking shot at fast speed follows the subject in continuous motion"),
    ARC_SHOT("Orbit Arc", "the camera moves in a slow arc shot around the subject"),
    PULL_OUT("Slow Pull-Out", "the camera pulls out with small amplitude at slow speed revealing the surrounding environment"),
    STATIC_CLOSEUP("Static Close-Up", "the camera holds a steady static close-up shot with shallow depth of field")
}

/**
 * Official MiniMax pi-H3 1.5 Prompt Rewriter (aligned with h3-prompt-writing / base-en.txt).
 *
 * Formats user prompts into the exact three-section multimodal schema
 * (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`) plus
 * keyframe alignment headers for I2VA / FL2VA before feeding into the on-device
 * Qwen3-VL-4B ClipProj v3.1 text encoder (zero extra RAM overhead).
 */
object H3PromptRewriter {

    /**
     * System prompt for optional full-LLM autoregressive Qwen3-VL-4B rewriting when
     * `qwen3_vl_4b/llm.mnn` is present on device.
     */
    const val H3_QWEN_SYSTEM_PROMPT =
        "Rewrite the user's video request into the exact MiniMax H3 three-section format:\n" +
        "integrated_multimodal_description: [Shot 1] <style, composition, camera motion + amplitude + speed, concrete visual actions and diegetic sounds>\n\n" +
        "overall_soundscape: <1-3 English sentences describing ambient sound and physical foley>\n\n" +
        "non_diegetic_music: <1-2 English sentences describing instrumentation, tempo, and dynamics, or N/A>"

    fun isAlreadyH3Formatted(prompt: String): Boolean {
        val lower = prompt.lowercase(Locale.US)
        return lower.contains("integrated_multimodal_description:") &&
            lower.contains("overall_soundscape:")
    }

    fun rewrite(
        rawPrompt: String,
        mode: GenerationMode,
        durationSec: Int,
        enableAudio: Boolean,
        style: H3StylePreset = H3StylePreset.CINEMATIC,
        camera: H3CameraPreset = H3CameraPreset.AUTO
    ): String {
        val cleaned = rawPrompt.trim()
        if (cleaned.isEmpty()) return cleaned
        if (isAlreadyH3Formatted(cleaned)) {
            return ensureKeyframeHeader(cleaned, mode, durationSec)
        }

        val durationFormatted = String.format(Locale.US, "%.2f", durationSec.coerceAtLeast(1).toDouble())
        val header = when (mode) {
            GenerationMode.T2VA -> ""
            GenerationMode.I2VA ->
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            GenerationMode.FL2VA ->
                "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the ${durationFormatted}-second mark of the target video.\n\n"
        }

        val bodyCore = when (mode) {
            GenerationMode.T2VA ->
                "${style.openingTag}, ${camera.clause}. $cleaned Natural directional lighting, crisp surface textures, and coherent physical motion unfold continuously over ${durationFormatted} seconds."
            GenerationMode.I2VA ->
                "${style.openingTag}, starting from the exact subject, appearance, lighting, and framing established in <Picture 1>, ${camera.clause}. $cleaned The motion develops smoothly forward from the opening frame while preserving subject identity and spatial layout."
            GenerationMode.FL2VA ->
                "${style.openingTag}, beginning in the exact pose, lighting, and composition established by Picture 1, ${camera.clause}. $cleaned The action progresses continuously and converges smoothly into the exact framing and state established by Picture 2 at ${durationFormatted} seconds."
        }

        val soundscape = if (enableAudio) inferSoundscape(cleaned) else "N/A"
        val music = if (enableAudio) inferMusic(cleaned, style) else "N/A"

        return buildString {
            append(header)
            append("integrated_multimodal_description: [Shot 1] ")
            append(bodyCore)
            append("\n\noverall_soundscape: ")
            append(soundscape)
            append("\n\nnon_diegetic_music: ")
            append(music)
        }
    }

    private fun ensureKeyframeHeader(formatted: String, mode: GenerationMode, durationSec: Int): String {
        val lower = formatted.lowercase(Locale.US)
        val durationFormatted = String.format(Locale.US, "%.2f", durationSec.coerceAtLeast(1).toDouble())
        return when (mode) {
            GenerationMode.I2VA -> if (!lower.startsWith("for the target video")) {
                "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n$formatted"
            } else formatted
            GenerationMode.FL2VA -> if (!lower.startsWith("how the reference pictures align")) {
                "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the ${durationFormatted}-second mark of the target video.\n\n$formatted"
            } else formatted
            GenerationMode.T2VA -> formatted
        }
    }

    private fun inferSoundscape(text: String): String {
        val t = text.lowercase(Locale.US)
        return when {
            listOf("rain", "雨", "neon", "street", "alley", "tokyo", "city").any { it in t } ->
                "Steady rain patters on wet pavement and awnings over distant muted city ambience and passing footsteps."
            listOf("car", "ferrari", "motorcycle", "bike", "road", "highway", "跑車", "車").any { it in t } ->
                "A resonant engine accelerates smoothly over tire grip on asphalt and rushing exterior wind."
            listOf("ocean", "sea", "wave", "beach", "coast", "海", "浪").any { it in t } ->
                "Steady ocean waves roll and break along the shore beneath a crisp coastal breeze."
            listOf("cat", "kitten", "dog", "animal", "貓", "狗").any { it in t } ->
                "Quiet natural room ambience with soft footsteps, gentle breathing, and subtle movement foley."
            listOf("coffee", "matcha", "ramen", "cook", "pour", "kitchen", "麵", "咖啡", "茶").any { it in t } ->
                "Crisp pouring liquid, gentle simmering, and subtle ceramic clinks over warm indoor ambience."
            else ->
                "Natural environmental ambience and subtle synchronized physical movement sounds matching the scene."
        }
    }

    private fun inferMusic(text: String, style: H3StylePreset): String {
        val t = text.lowercase(Locale.US)
        return when {
            style == H3StylePreset.ANIME_2D ->
                "Expressive solo piano arpeggios at a gentle tempo, joined by warm sustained violin harmonies."
            listOf("cyberpunk", "neon", "motorcycle", "futuristic", "賽博").any { it in t } ->
                "Pulsing analog synth bass and crisp electronic percussion at a fast tempo."
            listOf("car", "ferrari", "drone", "fpv", "mountain", "跑車").any { it in t } ->
                "Driving percussion and layered orchestral strings at a brisk tempo, building steadily."
            listOf("cat", "kitten", "coffee", "matcha", "café", "貓", "咖啡").any { it in t } ->
                "Light acoustic guitar and warm electric-piano chords at a relaxed moderate tempo."
            else ->
                "Warm cinematic strings and sparse piano notes at a moderate tempo, fading softly at the end."
        }
    }
}
