#!/usr/bin/env python3
"""
Pre-compute Qwen3-VL-4B + ClipProj v3.1 text embeddings into compact binary files (.bin)
so Android/iOS devices can load prompt embeddings in <1ms during rapid DiT/DWD testing.

Binary format (matches PiH3Diffusion::loadPrecomputedTextBin):
  int32 seq_len
  int32 dim (= 5120)
  float32 data[seq_len * 5120]
"""
import argparse
import struct
import subprocess
from pathlib import Path

import MNN.expr as F
import MNN.nn as nn
import numpy as np

QWEN_DIM = 2560
TEXT_DIM = 5120
WEIGHT_BASE = 2272396978
SCALE_BASE = 2661353138
GROUP_SIZE = 64

SAMPLE_PROMPTS = {
    "sports_basketball": (
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic sports photography, "
        "a basketball player jumping high for a powerful slam dunk on an outdoor sunset court with warm orange sky.\n\n"
        "overall_soundscape: Sneakers squeaking on asphalt, crowd cheering.\n\nnon_diegetic_music: Upbeat drums."
    ),
    "sports_surfing": (
        "integrated_multimodal_description: [Shot 1] Live-action, action camera shot, "
        "a skilled surfer carving across a huge bright turquoise ocean wave with white sea spray flying in sunlight.\n\n"
        "overall_soundscape: Crashing ocean waves.\n\nnon_diegetic_music: Acoustic guitar."
    ),
    "driving_mountain": (
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic aerial drone tracking shot, "
        "a sleek bright red sports car speeding along a winding coastal mountain highway at golden hour.\n\n"
        "overall_soundscape: Deep sports car engine roaring.\n\nnon_diegetic_music: Driving synth beat."
    ),
    "nature_waterfall": (
        "integrated_multimodal_description: [Shot 1] Live-action, nature cinematography, "
        "a majestic tall waterfall cascading down lush mossy green cliffs into a crystal clear emerald river.\n\n"
        "overall_soundscape: Thundering waterfall and tropical birds.\n\nnon_diegetic_music: Peaceful ambient strings."
    ),
    "nature_aurora": (
        "integrated_multimodal_description: [Shot 1] Live-action, cinematic time-lapse photography, "
        "vibrant glowing green and purple northern lights aurora dancing across a starry night sky above snow mountains.\n\n"
        "overall_soundscape: Gentle arctic wind.\n\nnon_diegetic_music: Soft piano pads."
    ),
}


def load_bpe_vocab(tokenizer_txt: Path):
    lines = tokenizer_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    vocab_size = int(lines[3].split()[0])
    vocab = {}
    for idx in range(vocab_size):
        tok = lines[4 + idx]
        if tok:
            vocab[tok] = idx
    return vocab


def tokenize_qwen3(text: str, vocab: dict):
    def enc(s: str):
        bpe = s.replace(" ", "\u0120").replace("\n", "\u010a")
        out = []
        i, n = 0, len(bpe)
        while i < n:
            matched = None
            for l in range(min(32, n - i), 0, -1):
                sub = bpe[i:i + l]
                if sub in vocab:
                    matched = (vocab[sub], l)
                    break
            if matched:
                out.append(matched[0])
                i += matched[1]
            else:
                out.append(ord(bpe[i]) & 0xFF)
                i += 1
        return out

    ids = [151644] + enc("user\n" + text) + [151645] + enc("\n") + [151644] + enc("assistant\n")
    return ids[:256]


def dequant_token_embeds(weight_path: Path, ids):
    num_groups = QWEN_DIM // GROUP_SIZE
    embeds = np.zeros((len(ids), QWEN_DIM), dtype=np.float32)
    with open(weight_path, "rb") as f:
        for i, tok in enumerate(ids):
            tok = max(0, min(151935, int(tok)))
            f.seek(WEIGHT_BASE + tok * QWEN_DIM)
            q_row = np.frombuffer(f.read(QWEN_DIM), dtype=np.int8).astype(np.float32)
            f.seek(SCALE_BASE + tok * num_groups * 2 * 4)
            sz = np.frombuffer(f.read(num_groups * 2 * 4), dtype=np.float32).reshape(num_groups, 2)
            embeds[i] = (q_row.reshape(num_groups, GROUP_SIZE) * sz[:, 1:2] + sz[:, 0:1]).reshape(QWEN_DIM)
    return embeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnn-dir", type=Path, default=Path("/Users/scsonic/Documents/Android-Pi-H3/mnn_out"))
    parser.add_argument("--output-dir", type=Path, default=Path("/Users/scsonic/Documents/Android-Pi-H3/text_bins"))
    parser.add_argument("--push-to-phone", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qwen_dir = args.mnn_dir / "qwen3_vl_4b"
    vocab = load_bpe_vocab(qwen_dir / "tokenizer.txt")
    print(f"[Tokenizer] Loaded {len(vocab)} BPE tokens")

    qwen_mod = nn.load_module_from_file(
        str(qwen_dir / "llm.mnn"),
        ["input_ids", "attention_mask", "position_ids", "past_key_values", "logits_index", "deepstack_embeds"],
        ["hidden_states", "presents"],
    )
    proj_mod = nn.load_module_from_file(
        str(args.mnn_dir / "text_proj_int4.mnn"),
        ["qwen_hidden"],
        ["text_embeds"],
    )

    phone_dir = "/sdcard/Android/data/com.example.pih3video/files/PiH3_MNN/text_bins"
    if args.push_to_phone:
        subprocess.run(["adb", "shell", f"mkdir -p {phone_dir}"], check=True)

    for name, prompt in SAMPLE_PROMPTS.items():
        ids = tokenize_qwen3(prompt, vocab)
        emb = dequant_token_embeds(qwen_dir / "llm.mnn.weight", ids)
        L = len(ids)
        qwen_hidden = np.zeros((L, QWEN_DIM), dtype=np.float32)

        past_kv = F.placeholder([36, 2, 1, 0, 8, 128], F.NCHW, F.float)
        zero_deep = np.zeros((3, 1, QWEN_DIM), dtype=np.float32)
        zero_idx = np.array([0], dtype=np.int32)

        for t in range(L):
            mask = np.zeros((1, 1, 1, t + 1), dtype=np.float32)
            pos = np.array([[t], [t], [t]], dtype=np.int32)
            outs = qwen_mod.forward([
                F.const(emb[t:t + 1].reshape(1, 1, QWEN_DIM), [1, 1, QWEN_DIM], F.NCHW),
                F.const(mask, [1, 1, 1, t + 1], F.NCHW),
                F.const(pos, [3, 1], F.NCHW, F.int),
                past_kv,
                F.const(zero_idx, [1], F.NCHW, F.int),
                F.const(zero_deep, [3, 1, QWEN_DIM], F.NCHW),
            ])
            qwen_hidden[t] = np.array(outs[0].read()).reshape(QWEN_DIM)
            past_kv = outs[1]

        proj_out = np.array(
            proj_mod.forward([F.const(qwen_hidden.reshape(1, L, QWEN_DIM), [1, L, QWEN_DIM], F.NCHW)])[0].read()
        ).astype(np.float32).reshape(L, TEXT_DIM)

        out_bin = args.output_dir / f"text_embeds_{name}.bin"
        with open(out_bin, "wb") as f:
            f.write(struct.pack("<ii", L, TEXT_DIM))
            f.write(proj_out.tobytes())
        print(f"[OK] {out_bin.name}: tokens={L}, size={out_bin.stat().st_size/1e6:.2f} MB")

        if args.push_to_phone:
            subprocess.run(["adb", "push", str(out_bin), f"{phone_dir}/"], check=True)


if __name__ == "__main__":
    main()
