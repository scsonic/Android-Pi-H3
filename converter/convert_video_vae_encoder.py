#!/usr/bin/env python3
"""
Extract ONLY the Encoder half of minimax_h3_video_vae_fp16.safetensors (180M -> 60M via exact T=1
causal-replicate temporal kernel folding into Conv2d) and export to MNN INT8 for I2VA / FL2VA
single-keyframe encoding on Android OpenCL.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.nin_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class VideoVaeEncoderSingleFrame(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, 128, 3, padding=1)
        # 6 stages matching encoder.down.0..5, with spatial 2x downsample on stages 0,1,2,3 (16x total)
        spec = [
            (128, 128, True),
            (128, 256, True),
            (256, 256, True),
            (256, 512, True),
            (512, 512, False),
            (512, 1024, False),
        ]
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for in_ch, out_ch, has_down in spec:
            self.stages.append(nn.Sequential(ResBlock2D(in_ch, out_ch), ResBlock2D(out_ch, out_ch)))
            self.downsamples.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1) if has_down else nn.Identity())

        self.norm_out = nn.GroupNorm(32, 1024, eps=1e-6)
        self.conv_out = nn.Conv2d(1024, 48, 3, padding=1)
        self.quant_conv = nn.Conv2d(48, 48, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Accept [1, 3, 1, H, W] -> squeeze T=1 -> [1, 3, H, W]
        x = image.squeeze(2)
        h = self.conv_in(x)
        for stage, down in zip(self.stages, self.downsamples):
            h = stage(h)
            h = down(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        moments = self.quant_conv(h)
        mean, _ = moments.chunk(2, dim=1)  # [1, 24, H/16, W/16]
        return mean.unsqueeze(2)  # [1, 24, 1, H/16, W/16]


def load_folded_encoder(vae_path: Path) -> VideoVaeEncoderSingleFrame:
    model = VideoVaeEncoderSingleFrame().eval()
    with safe_open(str(vae_path), framework="numpy") as f, torch.no_grad():
        def load_conv(conv: nn.Conv2d, prefix: str):
            w = f.get_tensor(f"{prefix}.weight").astype(np.float32)
            # Fold temporal kernel dim (axis 2) for exact T=1 causal replicate-pad equivalence
            if w.ndim == 5:
                w = w.sum(axis=2)
            conv.weight.copy_(torch.from_numpy(w))
            conv.bias.copy_(torch.from_numpy(f.get_tensor(f"{prefix}.bias").astype(np.float32)))

        def load_gn(gn: nn.GroupNorm, prefix: str):
            gn.weight.copy_(torch.from_numpy(f.get_tensor(f"{prefix}.weight").astype(np.float32)))
            gn.bias.copy_(torch.from_numpy(f.get_tensor(f"{prefix}.bias").astype(np.float32)))

        load_conv(model.conv_in, "encoder.conv_in")
        for s_idx, (stage, down) in enumerate(zip(model.stages, model.downsamples)):
            for b_idx in range(2):
                blk: ResBlock2D = stage[b_idx]
                p = f"encoder.down.{s_idx}.block.{b_idx}"
                load_gn(blk.norm1, f"{p}.norm1")
                load_conv(blk.conv1, f"{p}.conv1")
                load_gn(blk.norm2, f"{p}.norm2")
                load_conv(blk.conv2, f"{p}.conv2")
                if blk.nin_shortcut is not None:
                    load_conv(blk.nin_shortcut, f"{p}.nin_shortcut")
            if isinstance(down, nn.Conv2d):
                load_conv(down, f"encoder.down.{s_idx}.downsample.conv")

        load_gn(model.norm_out, "encoder.norm_out")
        load_conv(model.conv_out, "encoder.conv_out")
        load_conv(model.quant_conv, "quant_conv")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mnn-convert", type=str, default="/Users/scsonic/miniconda3/bin/MNNConvert")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_folded_encoder(args.vae)

    onnx_path = args.output_dir / "_tmp_video_vae_enc.onnx"
    mnn_path = args.output_dir / "video_vae_encoder_int4.mnn"

    torch.onnx.export(
        model,
        (torch.randn(1, 3, 1, 256, 256),),
        str(onnx_path),
        input_names=["image"],
        output_names=["latent"],
        dynamic_axes={"image": {3: "height", 4: "width"}, "latent": {3: "h_lat", 4: "w_lat"}},
        opset_version=17,
        dynamo=False,
    )

    subprocess.run([
        args.mnn_convert, "-f", "ONNX", "--modelFile", str(onnx_path),
        "--MNNModel", str(mnn_path), "--bizCode", "pih3", "--fp16",
        "--weightQuantBits", "8", "--weightQuantAsymmetric"
    ], check=True)
    onnx_path.unlink(missing_ok=True)
    print(f"[OK] {mnn_path} ({mnn_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
