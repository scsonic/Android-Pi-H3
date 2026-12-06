#!/usr/bin/env python3
"""Sequential 960x544 5-second (124-frame) Android Demo Queue.
All prompts follow the official h3-prompt-writing (base-en.txt) specification.
Runs strictly one-by-one with a 30-second thermal cooldown between videos.
Outputs are saved locally in work_models/android_preview_mp4/ and logged to android_calibration_log.{md,jsonl}.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/scsonic/Documents/Android-Pi-H3/converter")
import run_android_hires_calibration as cal

VIRAL_DEMO_QUEUE = [
    {
        "name": "demo_03_i2v_kitten_playful_960x544_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": "/data/local/tmp/i2v_inputs/cc0_03_cat_portrait.png",
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 77,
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
    {
        "name": "demo_03a_i2v_miku_cosplay_640x832_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": "/data/local/tmp/i2v_inputs/ai_miku_demo.jpg",
        "width": 640,
        "height": 832,
        "frames": 124,
        "steps": 2,
        "seed": 39,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action, natural shallow-depth-of-field full-body portrait "
            "in a bright sunlit loft studio, the young woman cosplaying with long turquoise twin-tails, headset, white "
            "sleeveless collared top, turquoise tie, pleated black skirt with blue lace trim, detached black sleeves, "
            "and glossy black thigh-high boots shown in <Picture 1> preserves her exact face, outfit, lighting, and "
            "studio background. The camera pushes in with small amplitude at slow speed as she lowers her raised foot "
            "lightly onto the concrete floor, beams with a warm cheerful smile, tilts her head playfully, and lifts her "
            "right hand to wave toward the camera while her long turquoise twin-tails sway gently in the bright studio light.\n\n"
            "overall_soundscape: Quiet bright studio room ambience fills the space as her heeled boot taps lightly on "
            "the concrete floor and fabric rustles softly with her movement.\n\n"
            "non_diegetic_music: Upbeat sparkling synth-pop keys and light acoustic percussion at a lively moderate tempo."
        ),
    },
    {
        "name": "demo_03b_i2v_waterfall_mist_960x544_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": "/data/local/tmp/i2v_inputs/cc0_01_waterfall.png",
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 101,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action, natural documentary cinematography, the lush "
            "waterfall, mossy cliff rocks, and surrounding green foliage shown in <Picture 1> are preserved in their "
            "exact composition and lighting. The camera pushes in with small amplitude at slow speed as the cascading "
            "white water plunges continuously down the rock face, sending fine shimmering mist drifting upward across "
            "the sunlit ferns while ripples fan smoothly outward across the emerald pool below.\n\n"
            "overall_soundscape: A rich steady roar of rushing waterfall water echoes off the wet canyon walls while "
            "soft spray hisses over rustling forest leaves and distant birdsong.\n\n"
            "non_diegetic_music: Soft sustained ambient strings and gentle harp harmonics at a slow tempo."
        ),
    },
    {
        "name": "demo_03c_i2v_mountain_lake_960x544_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": "/data/local/tmp/i2v_inputs/cc0_02_mountain_lake.png",
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 202,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic landscape shot, the alpine mountain "
            "peaks, forested shoreline, and tranquil lake shown in <Picture 1> maintain their exact geometry, colors, "
            "and framing. The camera trucks right with small amplitude at slow speed as a gentle mountain breeze "
            "creates delicate shimmering ripples across the mirror-like water surface, soft clouds drift slowly past "
            "the distant peaks, and golden sunlight gradually shifts across the slopes.\n\n"
            "overall_soundscape: Gentle water laps softly along the rocky shore beneath a calm alpine breeze rustling "
            "through distant pine trees.\n\n"
            "non_diegetic_music: Warm solo piano chords and wide airy cello notes at a slow tempo."
        ),
    },
    {
        "name": "demo_04_t2v_cyberpunk_motorcycle_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 2077,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a low-angle tracking shot at fast speed "
            "follows a rider in a matte-black helmet and dark jacket leaning a sleek futuristic electric superbike "
            "through a rain-slicked neon expressway at night. Magenta and cyan skyscraper billboards reflect in long "
            "streaks across the wet asphalt while glowing red tail-light trails streak past in the adjacent lanes and "
            "fine water spray kicks up from the rear tire. [Shot 2] At 00:02.700, the camera cuts to a tight front-side "
            "tracking shot of the helmet visor reflecting towering neon signs as the rider twists the throttle and "
            "surges into an illuminated highway tunnel.\n\n"
            "overall_soundscape: A high-pitched electric motor whines upward in pitch over the hiss of wet tires "
            "slicing through rainwater. Gusts of tunnel wind rush past as distant city traffic whooshes by.\n\n"
            "non_diegetic_music: Pulsing analog synth bass and crisp electronic percussion at a fast tempo, swelling "
            "with bright arpeggiated synthesizer notes after the cut."
        ),
    },
    {
        "name": "demo_05_t2v_alpine_glacier_fpv_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 314,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a sweeping FPV aerial tracking shot at "
            "fast speed skims over a razor-sharp snow-covered Alpine mountain ridge bathed in crisp morning sunlight, "
            "then dives smoothly down a steep icy cliff face with slight roll clockwise. Wisps of golden cloud drift "
            "across the dark granite rock and glittering snowdrifts as the camera levels out above a vivid turquoise "
            "glacial lake surrounded by evergreen pines far below.\n\n"
            "overall_soundscape: Brisk high-altitude mountain wind rushes steadily past the lens with soft gusts "
            "swelling during the steep descent over the snow ridge.\n\n"
            "non_diegetic_music: Wide sustained orchestral strings and warm brass chords at a moderate tempo, rising "
            "gradually in volume as the glacial lake opens into view."
        ),
    },
    {
        "name": "demo_06_t2v_matcha_latte_macro_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 512,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, macro commercial close-up, a static shot frames a "
            "clear ribbed glass filled with crystal-clear ice cubes and creamy white oat milk resting on a warm sunlit "
            "wooden café table. From the upper right, a ceramic spout pours a smooth stream of vibrant emerald-green "
            "matcha directly over the ice. The camera pushes in with small amplitude at slow speed as rich green "
            "clouds billow downward through the white milk, swirling into marbled ribbons while condensation beads "
            "glisten on the glass.\n\n"
            "overall_soundscape: Liquid pours steadily into the glass as ice cubes clink crisply against the ribbed "
            "walls. Soft distant café chatter and a quiet espresso machine hiss hum gently in the background.\n\n"
            "non_diegetic_music: Light acoustic Rhodes piano and soft fingerstyle guitar at a relaxed tempo."
        ),
    },
    {
        "name": "demo_07_t2v_anime_ocean_train_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 888,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] 2D-animated, detailed hand-painted anime film style, a wide "
            "tracking shot at moderate speed glides beside a vintage cream-and-blue coastal commuter train skimming "
            "across submerged railway tracks over a vast shallow ocean mirror at fiery golden-pink twilight. Towering "
            "peach and violet cumulus clouds reflect across the glassy water as silver ripples fan outward from the "
            "train wheels. Warm interior cabin lights glow softly through the passing windows while sea breeze carries "
            "sparkling mist across the horizon.\n\n"
            "overall_soundscape: Rhythmic metallic rail clacks echo softly over the gentle splash of shallow ocean "
            "water parting around the wheels and a steady warm coastal breeze.\n\n"
            "non_diegetic_music: Expressive solo piano arpeggios at a gentle tempo, joined by warm sustained violin "
            "harmonies that swell softly."
        ),
    },
    {
        "name": "demo_08_t2v_bioluminescent_jellyfish_960x544_5s",
        "mode": "t2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": None,
        "width": 960,
        "height": 544,
        "frames": 124,
        "steps": 2,
        "seed": 999,
        "prompt": (
            "integrated_multimodal_description: [Shot 1] Live-action, deep-sea nature documentary macro shot, a slow "
            "arc shot moves gently around a cluster of translucent bioluminescent jellyfish drifting upward through "
            "pitch-black abyssal ocean water. Electric cyan and luminous violet waves ripple rhythmically along their "
            "delicate bells as long gossamer tentacles trail gracefully behind them, illuminating tiny specks of "
            "floating marine snow in the surrounding darkness.\n\n"
            "overall_soundscape: Deep muffled underwater currents and soft low-frequency hydrophone ambience surround "
            "subtle quiet water movement as the jellyfish bells contract.\n\n"
            "non_diegetic_music: Ethereal glass-harp tones and deep ambient synth pads at a very slow tempo."
        ),
    },
]


def main():
    for idx, c in enumerate(VIRAL_DEMO_QUEUE, start=1):
        mp4 = cal.MP4_OUT / f"{c['name']}.mp4"
        if mp4.exists() and mp4.stat().st_size > 100_000:
            print(f"[SKIP] ({idx}/{len(VIRAL_DEMO_QUEUE)}) {c['name']} already exists ({mp4.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        print(f"\n>>> Starting Demo {idx}/{len(VIRAL_DEMO_QUEUE)}: {c['name']} <<<", flush=True)
        rec = cal.run_case(c)
        print(
            f"[QUEUE_DONE] ({idx}/{len(VIRAL_DEMO_QUEUE)}) {c['name']}: rc={rec['rc']} frames={rec['frame_count']} "
            f"time={rec['elapsed_sec']}s VmHWM={rec['memory']['peak_vmhwm_gb']}GB "
            f"SysDelta={rec['memory']['peak_sys_delta_gb']}GB",
            flush=True,
        )
        if idx < len(VIRAL_DEMO_QUEUE):
            print("[COOLDOWN] Sleeping 30s for thermal cooldown before next video...", flush=True)
            time.sleep(30)
    print("\n=== ALL 6 VIRAL 960x544 5S ANDROID DEMOS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
