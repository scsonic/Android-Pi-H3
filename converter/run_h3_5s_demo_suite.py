#!/usr/bin/env python3
"""Run 3 H3-Prompt-Rewriter-formatted 5-second (124 frames, 960x544) Android demos
using the P0-aligned Pi-H3 1.5 engine (5-latent windowed DWD + BF16 CPU + Qwen3 BPE).
All outputs stay local in work_models/android_preview_mp4/ for user review.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/Users/scsonic/Documents/Android-Pi-H3/converter")
import run_android_hires_calibration as cal

DEMO_CASES = [
    {
        "name": "demo_01_t2v_coastal_supercar_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,  # 17*7 + 5 = 124 frames (5.17s @ 24fps, 37 latents)
        "steps": 2,
        "seed": 42,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a low-angle tracking shot follows a "
            "glossy red mid-engine supercar accelerating swiftly around a sweeping coastal cliffside highway during "
            "golden hour. Sunlight reflects in warm amber streaks across the sculpted rear fenders and glass engine "
            "cover while metal guardrails blur past on the left and deep blue ocean waves break against rocky cliffs "
            "far below. [Shot 2] At 00:02.800, the camera cuts to a front-three-quarter tracking shot at fast speed as "
            "the supercar powers out of the bend directly into the low golden sun, its wheels spinning rapidly over "
            "the dark asphalt and a brief swirl of fine dust lifting behind the rear diffuser.\n\n"
            "overall_soundscape: A high-pitched V8 engine roars and climbs through a crisp upshift as tires grip the "
            "asphalt. Coastal wind rushes past the body panels over the distant steady rumble of ocean surf.\n\n"
            "non_diegetic_music: Driving electric-bass pulses and tight percussion at a fast tempo, building steadily "
            "with layered synth strings through the final cut."
        ),
    },
    {
        "name": "demo_02_t2v_tokyo_rain_ramen_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 108,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium-wide shot frames a narrow "
            "rain-slicked Tokyo alleyway at night, lined with glowing warm paper lanterns and a red neon sign reading "
            "\"RAMEN\" reflected across wet dark pavement. The camera pushes in with small amplitude at slow speed "
            "toward an open wooden ramen counter beneath a navy fabric noren curtain. Inside the warm amber light, "
            "a chef in a dark apron lifts a wire noodle strainer from a boiling metal pot, sending thick curls of "
            "white steam rising past the counter as silver raindrops streak downward in the foreground.\n\n"
            "overall_soundscape: Steady evening rain patters on awnings and puddles while boiling broth simmers loudly "
            "behind the counter. Water drains briskly from the noodle strainer with a soft metallic clink.\n\n"
            "non_diegetic_music: Sparse warm electric-piano chords at a slow tempo, accompanied by a gentle brushed "
            "snare rhythm."
        ),
    },
    {
        "name": "demo_03_i2v_kitten_playful_960x544_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": "/data/local/tmp/i2v_inputs/cc0_03_cat_portrait.png",
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 42,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action, natural shallow-depth-of-field close-up, the "
            "fluffy grey kitten shown in <Picture 1> remains in the warm sunlit indoor setting, preserving its exact "
            "soft grey fur, bright golden eyes, posture, and background bokeh. The camera pushes in with small "
            "amplitude at slow speed as the kitten tilts its head curiously to the left, twitches both ears, and blinks "
            "gently. It then lifts its front paw to bat playfully at a tiny floating mote of sunlit dust before "
            "lowering its paw and leaning slightly forward with wide alert eyes.\n\n"
            "overall_soundscape: Quiet warm room ambience fills the background as tiny soft paws tap lightly and "
            "gentle breathing and a faint soft purr become audible.\n\n"
            "non_diegetic_music: Delicate plucked acoustic-guitar notes at a gentle moderate tempo, fading softly at the end."
        ),
    },
]


def main():
    for c in DEMO_CASES:
        rec = cal.run_case(c)
        print(
            f"[DEMO_DONE] {c['name']}: rc={rec['rc']} frames={rec['frame_count']} "
            f"time={rec['elapsed_sec']}s VmHWM={rec['memory']['peak_vmhwm_gb']}GB "
            f"SysDelta={rec['memory']['peak_sys_delta_gb']}GB",
            flush=True,
        )
    print("=== ALL 3 H3 5-SECOND ANDROID DEMOS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
