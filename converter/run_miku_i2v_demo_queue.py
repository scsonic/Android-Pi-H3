#!/usr/bin/env python3
"""Sequential I2VA 5-second (640x832, 124-frame) Demo Queue using ai_miku_demo.jpg.
Actions: Dance, Walk, Catch Ball, Eating.
All prompts strictly follow the official h3-prompt-writing (base-en.txt) I2VA format.
Runs strictly one-by-one with a 30-second thermal cooldown between videos.
Outputs are saved locally in work_models/android_preview_mp4/ and logged to android_calibration_log.{md,jsonl}.
"""
import sys
import time

sys.path.insert(0, "/Users/scsonic/Documents/Android-Pi-H3/converter")
import run_android_hires_calibration as cal

MIKU_IMG = "/data/local/tmp/i2v_inputs/ai_miku_demo_640x832.png"

MIKU_IDENTITY = (
    "the young Japanese cosplayer shown in <Picture 1>—preserving her exact face, light-blue eyes, long flowing "
    "turquoise twin-tails with red-and-black hairclips, black headset with microphone boom, sleeveless white "
    "collared blouse with glossy cyan necktie, black detached arm sleeves, red '01' upper-arm tattoo, black "
    "pleated mini-skirt with cyan lace hem, glossy black thigh-high heeled boots, and the bright sunlit indoor "
    "loft studio with concrete-and-wood flooring and large windows"
)

MIKU_I2V_QUEUE = [
    {
        "name": "miku_01_i2v_dance_640x832_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": MIKU_IMG,
        "width": 640,
        "height": 832,
        "frames": 124,
        "steps": 2,
        "seed": 42,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            f"integrated_multimodal_description: [Shot 1] Live-action, cinematic full-body studio shot, {MIKU_IDENTITY}. "
            "The camera holds a smooth medium-wide tracking shot with slight handheld energy as she lowers her lifted "
            "left boot to the studio floor, flashes a bright cheerful smile, and launches into an energetic pop idol "
            "dance routine. She steps briskly side to side in rhythm, swings both black-sleeved arms upward and "
            "outward, executes a graceful 360-degree spin that makes her long turquoise twin-tails and black pleated "
            "skirt flare wide in the sunlit air, and lands squarely facing the lens with a playful two-finger peace "
            "sign beside her cheek.\n\n"
            "overall_soundscape: Crisp rhythmic taps of heeled boots echo lightly across the polished concrete and "
            "wooden studio floor, accompanied by the soft swish of pleated fabric and light energetic breathing.\n\n"
            "non_diegetic_music: Upbeat Japanese synth-pop at a fast tempo with bright sparkling keyboard arpeggios, "
            "punchy electronic drums, and a bouncy bassline."
        ),
    },
    {
        "name": "miku_02_i2v_walk_640x832_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": MIKU_IMG,
        "width": 640,
        "height": 832,
        "frames": 124,
        "steps": 2,
        "seed": 108,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            f"integrated_multimodal_description: [Shot 1] Live-action, natural sunlit studio shot, {MIKU_IDENTITY}. "
            "The camera pulls out with small amplitude at slow speed as she lowers her lifted left boot, relaxes her "
            "arms to her sides, and walks confidently forward across the concrete-and-wood studio floor toward the "
            "camera. Her glossy black thigh-high boots step steadily in natural stride while her long turquoise "
            "twin-tails and cyan necktie sway gently with each step. Near the end of the shot, she raises her right "
            "hand in a warm friendly wave while smiling brightly at the lens.\n\n"
            "overall_soundscape: Steady rhythmic clicks of heeled boots walking across the spacious studio floor "
            "beneath quiet sunlit room ambience and subtle rustling of clothing.\n\n"
            "non_diegetic_music: Light acoustic guitar and soft bright electric-piano chords at a relaxed walking tempo."
        ),
    },
    {
        "name": "miku_03_i2v_catch_ball_640x832_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": MIKU_IMG,
        "width": 640,
        "height": 832,
        "frames": 124,
        "steps": 2,
        "seed": 256,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            f"integrated_multimodal_description: [Shot 1] Live-action, crisp full-body studio shot, {MIKU_IDENTITY}. "
            "The camera holds a steady medium-wide shot with slight tracking motion as she plants her left boot on the "
            "floor and looks up attentively toward the upper right. A bright white-and-cyan volleyball arcs smoothly "
            "into the frame from off-screen right; she shifts her weight quickly, bends her knees slightly, and raises "
            "both black-sleeved hands to catch the ball cleanly against her chest. Her long turquoise twin-tails bounce "
            "forward with the momentum as she breaks into a delighted laugh and lightly tosses and catches the ball "
            "once in her hands.\n\n"
            "overall_soundscape: Quick boot steps shuffle on the studio floor, followed by the soft hollow thump of "
            "hands catching a volleyball and a brief bright happy laugh echoing softly in the room.\n\n"
            "non_diegetic_music: Playful plucked pizzicato strings and light percussion at a lively moderate tempo."
        ),
    },
    {
        "name": "miku_04_i2v_eating_640x832_5s",
        "mode": "i2va",
        "quant": "hybrid_int4dit_int8aux_p0aligned_5latdwd",
        "image": MIKU_IMG,
        "width": 640,
        "height": 832,
        "frames": 124,
        "steps": 2,
        "seed": 512,
        "prompt": (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            f"integrated_multimodal_description: [Shot 1] Live-action, warm sunlit studio portrait, {MIKU_IDENTITY}. "
            "The camera pushes in with small amplitude at slow speed toward a waist-up medium shot as she lowers her "
            "left boot, turns slightly to pick up a freshly folded Japanese strawberry whipped-cream crepe wrapped in "
            "white paper, and lifts it happily with both hands. She leans slightly forward, takes a neat joyful bite "
            "from the strawberry and cream, and smiles warmly with crinkled eyes while chewing gently as her long "
            "turquoise twin-tails sway softly over her shoulders.\n\n"
            "overall_soundscape: Quiet sunlit indoor studio ambience with the soft crinkle of crepe wrapping paper "
            "and subtle natural movement sounds.\n\n"
            "non_diegetic_music: Gentle cheerful café-style acoustic piano and light shaker rhythm at a relaxed tempo."
        ),
    },
]


def main():
    for idx, c in enumerate(MIKU_I2V_QUEUE, start=1):
        mp4 = cal.MP4_OUT / f"{c['name']}.mp4"
        if mp4.exists() and mp4.stat().st_size > 100_000:
            print(f"[SKIP] ({idx}/{len(MIKU_I2V_QUEUE)}) {c['name']} already exists ({mp4.stat().st_size/1e6:.1f} MB)", flush=True)
            continue
        print(f"\n>>> Starting Miku I2VA Demo {idx}/{len(MIKU_I2V_QUEUE)}: {c['name']} <<<", flush=True)
        rec = cal.run_case(c)
        print(
            f"[MIKU_DONE] ({idx}/{len(MIKU_I2V_QUEUE)}) {c['name']}: rc={rec['rc']} frames={rec['frame_count']} "
            f"time={rec['elapsed_sec']}s VmHWM={rec['memory']['peak_vmhwm_gb']}GB "
            f"SysDelta={rec['memory']['peak_sys_delta_gb']}GB",
            flush=True,
        )
        if idx < len(MIKU_I2V_QUEUE):
            print("[COOLDOWN] Sleeping 30s for thermal cooldown before next video...", flush=True)
            time.sleep(30)
    print("\n=== ALL 4 MIKU I2VA 640x832 5S ANDROID DEMOS FINISHED ===", flush=True)


if __name__ == "__main__":
    main()
