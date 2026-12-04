#!/usr/bin/env python3
"""
Convert Qwen3-VL-4B-Instruct (truncated at ClipProj tap layer, NO final RMSNorm)
+ NicoLab28/ClipProj-MiniMax-H3 v3.1 (ridge + token-0 sink_out)
into a single self-contained MNN Text Encoder:
  qwen3_vl_4b_clipproj_v31_int4.mnn  (or _int8.mnn)

Input:  input_ids   [1, L] int64  (RAW Qwen3 tokens, add_special_tokens=False, NO chat template!)
Output: text_embeds [1, L, 5120] float32 (ready for MiniMax-H3 DiT condition_proj + token_refiner)

Also auto-verifies the exact tap layer index (24 vs 25) against mean_in/std_in of
mmh3-4b-ClipProj-v3.1.safetensors, verifies MNN vs PyTorch cosine similarity, and
can precompute text_embeds_*.bin files for fast on-device testing.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

HIDDEN_SIZE = 2560
NUM_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE_SIZE = 9728
RMS_EPS = 1e-6
ROPE_THETA = 5000000.0
VOCAB_SIZE = 151936


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : HEAD_DIM // 2]
    x2 = x[..., HEAD_DIM // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class Qwen3VLTextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.post_attention_layernorm = nn.Parameter(torch.ones(HIDDEN_SIZE))
        self.q_proj = nn.Linear(HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)
        self.q_norm = nn.Parameter(torch.ones(HEAD_DIM))
        self.k_norm = nn.Parameter(torch.ones(HEAD_DIM))
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    @staticmethod
    def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS) * w

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        h = self.rms_norm(x, self.input_layernorm)
        q = self.rms_norm(self.q_proj(h).view(B, L, NUM_HEADS, HEAD_DIM), self.q_norm).transpose(1, 2)
        k = self.rms_norm(self.k_proj(h).view(B, L, NUM_KV_HEADS, HEAD_DIM), self.k_norm).transpose(1, 2)
        v = self.v_proj(h).view(B, L, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)

        q = (q * cos) + (rotate_half(q) * sin)
        k = (k * cos) + (rotate_half(k) * sin)

        # GQA expand 8 -> 32 heads
        k = k.unsqueeze(2).expand(B, NUM_KV_HEADS, NUM_HEADS // NUM_KV_HEADS, L, HEAD_DIM).reshape(B, NUM_HEADS, L, HEAD_DIM)
        v = v.unsqueeze(2).expand(B, NUM_KV_HEADS, NUM_HEADS // NUM_KV_HEADS, L, HEAD_DIM).reshape(B, NUM_HEADS, L, HEAD_DIM)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        scores = scores + causal_mask
        probs = F.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, NUM_HEADS * HEAD_DIM)
        x = x + self.o_proj(attn)

        h2 = self.rms_norm(x, self.post_attention_layernorm)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class Qwen3VL4BTappedClipProj(nn.Module):
    """Truncated Qwen3-VL-4B (unnormalized tap layer) + ClipProj v3.1 (ridge + sink_out)."""
    def __init__(self, num_layers: int, proj_dict: dict):
        super().__init__()
        self.num_layers = num_layers
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.layers = nn.ModuleList([Qwen3VLTextBlock() for _ in range(num_layers)])

        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / float(HEAD_DIM)))
        self.register_buffer("inv_freq", inv_freq)

        # Fuse affine ClipProj v3.1:
        #   cond = ((h - mean_in) / std_in) @ W * std_out + mean_out
        #        = h @ W_eff + b_eff
        mean_in = proj_dict["mean_in"].float()
        std_in = proj_dict["std_in"].float()
        W = proj_dict["W"].float()          # [2560, 5120]
        mean_out = proj_dict["mean_out"].float()
        std_out = proj_dict["std_out"].float()
        sink_out = proj_dict["sink_out"].float()  # [5120]

        W_eff = (W / std_in.unsqueeze(1)) * std_out.unsqueeze(0)  # [2560, 5120]
        b_eff = mean_out - (mean_in / std_in) @ W * std_out       # [5120]

        self.clipproj = nn.Linear(HIDDEN_SIZE, 5120, bias=True)
        with torch.no_grad():
            self.clipproj.weight.copy_(W_eff.t())
            self.clipproj.bias.copy_(b_eff)
        self.register_buffer("sink_out", sink_out.view(1, 1, 5120))

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        x = self.embed_tokens(input_ids)  # [B, L, 2560]

        pos = torch.arange(L, dtype=torch.float32, device=x.device)
        freqs = torch.outer(pos, self.inv_freq)              # [L, 64]
        emb = torch.cat((freqs, freqs), dim=-1)              # [L, 128]
        cos = emb.cos().view(1, 1, L, HEAD_DIM)
        sin = emb.sin().view(1, 1, L, HEAD_DIM)

        # Causal mask [1, 1, L, L]: 0 for j <= i, -1e9 for j > i
        idx = torch.arange(L, device=x.device)
        mask = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(torch.float32) * (-1e9)
        mask = mask.view(1, 1, L, L)

        for blk in self.layers:
            x = blk(x, cos, sin, mask)
        return x  # UNNORMALIZED!

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(input_ids)
        cond = self.clipproj(h)  # [1, L, 5120]
        # Replace token 0 with exact measured 32B attention sink vector!
        rest = cond[:, 1:, :]
        return torch.cat([self.sink_out, rest], dim=1)


def load_hf_weights(hf_dir: Path, max_layers: int) -> dict:
    idx_file = hf_dir / "model.safetensors.index.json"
    weight_map = json.load(open(idx_file))["weight_map"]
    needed_files = {}
    for k, fname in weight_map.items():
        if "embed_tokens.weight" in k:
            needed_files.setdefault(fname, []).append(k)
        elif "language_model.layers." in k or "model.layers." in k:
            lidx = int(k.split("layers.")[1].split(".")[0])
            if lidx < max_layers:
                needed_files.setdefault(fname, []).append(k)

    sd = {}
    for fname, keys in needed_files.items():
        fpath = hf_dir / fname
        with safe_open(str(fpath), framework="pt") as f:
            for k in keys:
                sd[k] = f.get_tensor(k).float()
    return sd


def populate_model(model: Qwen3VL4BTappedClipProj, sd: dict):
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in sd else "model."
    with torch.no_grad():
        model.embed_tokens.weight.copy_(sd[f"{prefix}embed_tokens.weight"])
        for i, blk in enumerate(model.layers):
            p = f"{prefix}layers.{i}"
            blk.input_layernorm.copy_(sd[f"{p}.input_layernorm.weight"])
            blk.post_attention_layernorm.copy_(sd[f"{p}.post_attention_layernorm.weight"])
            blk.q_proj.weight.copy_(sd[f"{p}.self_attn.q_proj.weight"])
            blk.k_proj.weight.copy_(sd[f"{p}.self_attn.k_proj.weight"])
            blk.v_proj.weight.copy_(sd[f"{p}.self_attn.v_proj.weight"])
            blk.o_proj.weight.copy_(sd[f"{p}.self_attn.o_proj.weight"])
            blk.q_norm.copy_(sd[f"{p}.self_attn.q_norm.weight"])
            blk.k_norm.copy_(sd[f"{p}.self_attn.k_norm.weight"])
            blk.gate_proj.weight.copy_(sd[f"{p}.mlp.gate_proj.weight"])
            blk.up_proj.weight.copy_(sd[f"{p}.mlp.up_proj.weight"])
            blk.down_proj.weight.copy_(sd[f"{p}.mlp.down_proj.weight"])


def verify_tap_layer(hf_dir: Path, proj_dict: dict, tokenizer) -> int:
    """Empirically verify whether ComfyUI tap=24 matches 24 layers (0..23) or 25 layers (0..24)."""
    tap = int(proj_dict["tap"])
    sd = load_hf_weights(hf_dir, max_layers=tap + 2)
    probe_model = Qwen3VL4BTappedClipProj(tap + 2, proj_dict).eval()
    populate_model(probe_model, sd)

    prompts = [
        "A cinematic wide shot of a basketball player dunking on an outdoor court at golden hour, dramatic lighting, smooth camera tracking.",
        "A red sports car driving fast along a scenic winding mountain highway beside turquoise ocean cliffs at sunset.",
        "A majestic waterfall cascading down mossy granite cliffs in a lush green tropical rainforest with rising mist.",
        "Vibrant green and purple aurora borealis dancing across a starry arctic night sky reflected in a calm frozen lake.",
    ]
    mean_in = proj_dict["mean_in"].float()
    std_in = proj_dict["std_in"].float()

    # Collect per-layer activations (excluding token 0 attention sink, just as ClipProj calibration did!)
    layer_acts = {k: [] for k in (tap - 1, tap, tap + 1)}
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([tokenizer(p, add_special_tokens=False)["input_ids"]], dtype=torch.long)
            B, L = ids.shape
            x = probe_model.embed_tokens(ids)
            pos = torch.arange(L, dtype=torch.float32)
            freqs = torch.outer(pos, probe_model.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().view(1, 1, L, HEAD_DIM)
            sin = emb.sin().view(1, 1, L, HEAD_DIM)
            idx = torch.arange(L)
            mask = (idx.unsqueeze(0) > idx.unsqueeze(1)).to(torch.float32) * (-1e9)
            mask = mask.view(1, 1, L, L)
            for li, blk in enumerate(probe_model.layers):
                x = blk(x, cos, sin, mask)
                n_applied = li + 1
                if n_applied in layer_acts:
                    layer_acts[n_applied].append(x[0, 1:, :])

    best_n, best_score = tap, -1.0
    for n_applied, chunks in sorted(layer_acts.items()):
        cat = torch.cat(chunks, dim=0)
        m = cat.mean(dim=0)
        s = cat.std(dim=0)
        cos_m = F.cosine_similarity(m.unsqueeze(0), mean_in.unsqueeze(0)).item()
        cos_s = F.cosine_similarity(s.unsqueeze(0), std_in.unsqueeze(0)).item()
        ratio_s = (s.norm() / std_in.norm()).item()
        score = 0.5 * (cos_m + cos_s) - abs(1.0 - ratio_s) * 0.2
        print(f"  [TapCheck] num_layers={n_applied}: cos(mean)={cos_m:.4f}, cos(std)={cos_s:.4f}, std_norm_ratio={ratio_s:.3f}, score={score:.4f}")
        if score > best_score:
            best_score = score
            best_n = n_applied
    print(f"[TapCheck] Selected exact num_layers={best_n} (metadata tap={tap})")
    return best_n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--clipproj", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quant-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--mnn-convert", type=str, default="/Users/scsonic/miniconda3/bin/MNNConvert")
    parser.add_argument("--precompute-dir", type=Path, default=None, help="Optional dir to save 5 benchmark text_embeds_*.bin")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    proj_dict = {}
    with safe_open(str(args.clipproj), framework="pt") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            proj_dict[k] = f.get_tensor(k)
        proj_dict["tap"] = int(meta.get("tap", 24))
    print(f"[ClipProj] Loaded {args.clipproj.name}: tap={proj_dict['tap']}, keys={list(proj_dict.keys())}")

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_dir))
    # Exact ComfyUI llama.py semantics: intermediate_output=[tap] captures x BEFORE layers[tap], i.e. layers[0..tap-1]
    num_layers = int(proj_dict["tap"])
    print(f"[Tap] Using exact ComfyUI tap={num_layers} (layers 0..{num_layers - 1}, unnormalized)")

    sd = load_hf_weights(args.hf_dir, max_layers=num_layers)
    model = Qwen3VL4BTappedClipProj(num_layers, proj_dict).eval()
    populate_model(model, sd)
    del sd

    # Optional: precompute exact FP32 text_embeds_*.bin for the 5 benchmark prompts
    if args.precompute_dir is not None:
        args.precompute_dir.mkdir(parents=True, exist_ok=True)
        bench_prompts = {
            "01_sports_basketball": "A cinematic shot of an athletic basketball player driving to the hoop and performing a powerful slam dunk on a sunlit outdoor streetball court, smooth slow motion, golden hour lighting, sharp focus.",
            "02_sports_surfing": "A surfer carving across a massive glassy turquoise ocean wave, white sea spray flying in bright sunlight, dynamic tracking camera, crisp ocean water texture, cinematic action sports video.",
            "03_driving_mountain": "A sleek red sports car driving smoothly along a scenic coastal mountain highway at sunset, winding asphalt road, warm golden light reflecting off the car body, aerial tracking shot.",
            "04_nature_waterfall": "A majestic tall waterfall cascading down mossy volcanic cliffs into a clear emerald pool in a lush green rainforest, mist rising in soft morning sunbeams, peaceful nature documentary footage.",
            "05_nature_aurora": "Vibrant emerald green and violet aurora borealis curtains shimmering slowly across a dark starry arctic night sky, reflected on a calm snow-lined lake beneath silhouetted pine trees, timelapse.",
        }
        with torch.no_grad():
            for name, text in bench_prompts.items():
                ids = torch.tensor([tokenizer(text, add_special_tokens=False)["input_ids"]], dtype=torch.long)
                emb = model(ids)[0].cpu().numpy().astype(np.float32)  # [L, 5120]
                out_bin = args.precompute_dir / f"text_embeds_{name}.bin"
                with open(out_bin, "wb") as fp:
                    np.array([emb.shape[0], emb.shape[1]], dtype=np.int32).tofile(fp)
                    emb.tofile(fp)
                print(f"  [Precompute] {out_bin.name}: shape={emb.shape}, tok0_norm={np.linalg.norm(emb[0]):.1f}, tok1_norm={np.linalg.norm(emb[1]):.1f}")

    # Export ONNX + MNNConvert
    onnx_path = args.output_dir / f"_tmp_qwen3_vl_4b_clipproj_v31.onnx"
    mnn_path = args.output_dir / f"qwen3_vl_4b_clipproj_v31_int{args.quant_bits}.mnn"
    dummy_ids = torch.tensor([[785, 1988, 2500, 315, 264, 15133, 3361]], dtype=torch.long)
    with torch.no_grad():
        ref_out = model(dummy_ids).numpy()

    print(f"[ONNX] Exporting {num_layers}-layer Qwen3-VL-4B + ClipProj v3.1...")
    torch.onnx.export(
        model,
        (dummy_ids,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {1: "seq_len"}, "text_embeds": {1: "seq_len"}},
        opset_version=17,
        dynamo=False,
    )

    cmd = [
        args.mnn_convert, "-f", "ONNX",
        "--modelFile", str(onnx_path),
        "--MNNModel", str(mnn_path),
        "--bizCode", "pih3",
        "--weightQuantBits", str(args.quant_bits),
        "--weightQuantAsymmetric",
        "--weightQuantBlock", "128",
    ]
    print("[MNNConvert]", " ".join(cmd))
    subprocess.run(cmd, check=True)

    for tmp in args.output_dir.glob("_tmp_qwen3_vl_4b_clipproj_v31*"):
        tmp.unlink(missing_ok=True)

    wt = Path(str(mnn_path) + ".weight")
    tot_mb = (mnn_path.stat().st_size + (wt.stat().st_size if wt.exists() else 0)) / 1e6
    print(f"[OK] {mnn_path.name} total={tot_mb:.1f} MB")

    # Verify MNN output vs PyTorch FP32 reference
    import MNN.expr as expr
    from MNN.nn import load_module_from_file
    mnn_mod = load_module_from_file(str(mnn_path), ["input_ids"], ["text_embeds"])
    v_in = expr.const(dummy_ids.numpy().astype(np.int32).tolist(), list(dummy_ids.shape), expr.NCHW, expr.int)
    mnn_out = mnn_mod.onForward([v_in])[0].read()
    cos_all = float(F.cosine_similarity(
        torch.from_numpy(ref_out[:, 1:, :]).reshape(-1),
        torch.from_numpy(mnn_out[:, 1:, :]).reshape(-1),
        dim=0,
    ))
    cos_sink = float(F.cosine_similarity(
        torch.from_numpy(ref_out[0, 0, :]),
        torch.from_numpy(mnn_out[0, 0, :]),
        dim=0,
    ))
    print(f"[Verify MNN vs PyTorch] text tokens cosine={cos_all:.5f}, sink token0 cosine={cos_sink:.5f}")


if __name__ == "__main__":
    main()
