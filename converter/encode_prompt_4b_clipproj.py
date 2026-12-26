#!/usr/bin/env python3
"""
Qwen3-VL-4B + ClipProj v3.1 (4B -> 32B 5120-dim) Single-Shot Prompt Encoder for MiniMax-H3.
Uses suryatmodulus/ClipProj-MiniMax-H3 v3.1 INT4 MNN (2.7 GB) to map Qwen3-VL-4B hidden states
directly into MiniMax-H3's 5120-dim Qwen3-VL-32B conditioning space in a single forward pass!
"""
import argparse
import struct
import subprocess
import time
from pathlib import Path

import MNN.expr as F
import MNN.nn as nn
import numpy as np

TEXT_DIM = 5120
DEFAULT_MODEL = Path("/Users/scsonic/Documents/Android-Pi-H3/mnn_out/qwen3_vl_4b_clipproj_v31/qwen3_vl_4b_clipproj_v31_int4.mnn")
DEFAULT_TOKENIZER = Path("/Users/scsonic/Documents/Android-Pi-H3/mnn_out/qwen3_vl_4b/tokenizer.txt")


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
                sub = bpe[i : i + l]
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


def main():
    ap = argparse.ArgumentParser(description="Encode prompt with Qwen3-VL-4B + ClipProj v3.1 -> MiniMax-H3 32B-space .bin")
    ap.add_argument("--prompt", required=True, help="Input text prompt")
    ap.add_argument("--output", type=Path, required=True, help="Output .bin path")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--push-device", default="", help="Optional adb device serial to push to /data/local/tmp/")
    args = ap.parse_args()

    t0 = time.time()
    vocab = load_bpe_vocab(args.tokenizer)
    ids = tokenize_qwen3(args.prompt, vocab)
    L = len(ids)

    mod = nn.load_module_from_file(str(args.model), ["input_ids"], ["text_embeds"])
    inp = F.const(np.array(ids, dtype=np.int32).reshape(1, L), [1, L], F.NCHW, F.int)
    out = np.array(mod.forward([inp])[0].read(), dtype=np.float32).reshape(L, TEXT_DIM)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(struct.pack("<ii", L, TEXT_DIM))
        f.write(out.tobytes())

    dt = time.time() - t0
    print(
        f"[4B->32B ClipProj v3.1] {args.output.name}: shape=({L}, {TEXT_DIM}) "
        f"min={np.nanmin(out):.2f} max={np.nanmax(out):.2f} std={np.nanstd(out):.2f} "
        f"nans={int(np.isnan(out).sum())} ({dt:.2f}s)"
    )

    if args.push_device:
        subprocess.run(
            ["adb", "-s", args.push_device, "push", str(args.output), f"/data/local/tmp/{args.output.name}"],
            check=True,
        )


if __name__ == "__main__":
    main()
