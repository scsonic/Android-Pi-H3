#!/usr/bin/env python3
"""
Extract ONLY the Encoder half of minimax_h3_video_vae_fp16.safetensors (exact T=1
causal-zero temporal truncation + reflect spatial padding + asymmetric (0,1,0,1)
reflect downsample padding matching ComfyUI comfy/ldm/minimax/vae.py 100%)
and export to MNN INT8 (FP32 activations) for I2VA / FL2VA single-keyframe encoding.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


class ReflectConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, pad_tuple=(1, 1, 1, 1)):
        super().__init__()
        self.pad_tuple = pad_tuple
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(self.pad_tuple):
            x = F.pad(x, self.pad_tuple, mode="reflect")
        return self.conv(x)


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6)
        self.conv1 = ReflectConv2d(in_ch, out_ch, 3, stride=1, pad_tuple=(1, 1, 1, 1))
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6)
        self.conv2 = ReflectConv2d(out_ch, out_ch, 3, stride=1, pad_tuple=(1, 1, 1, 1))
        self.nin_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.nin_shortcut is not None:
            x = self.nin_shortcut(x)
        return x + h


class VideoVaeEncoderSingleFrame(nn.Module):
    """Exact T=1 mathematical equivalent of ComfyUI EncoderFCN3D + quant_conv."""
    def __init__(self):
        super().__init__()
        self.conv_in = ReflectConv2d(3, 128, 3, stride=1, pad_tuple=(1, 1, 1, 1))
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
            # Official Downsample3D: spatial_pad=(0, 1, 0, 1) reflect + stride=2
            self.downsamples.append(
                ReflectConv2d(out_ch, out_ch, 3, stride=2, pad_tuple=(0, 1, 0, 1)) if has_down else nn.Identity()
            )

        self.norm_out = nn.GroupNorm(32, 1024, eps=1e-6)
        self.conv_out = ReflectConv2d(1024, 48, 3, stride=1, pad_tuple=(1, 1, 1, 1))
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


def load_exact_t1_encoder(vae_path: Path) -> VideoVaeEncoderSingleFrame:
    model = VideoVaeEncoderSingleFrame().eval()
    with safe_open(str(vae_path), framework="numpy") as f, torch.no_grad():
        def load_conv(mod, prefix: str):
            conv = mod.conv if isinstance(mod, ReflectConv2d) else mod
            w = f.get_tensor(f"{prefix}.weight").astype(np.float32)
            # Official CausalConv3d uses ZERO front-only temporal padding!
            # For T=1, padded input is [0, 0, x_0], so conv3d multiplies ONLY the last temporal tap w[:, :, -1, :, :]!
            if w.ndim == 5:
                w = w[:, :, -1, :, :]
            conv.weight.copy_(torch.from_numpy(np.ascontiguousarray(w)))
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
            if isinstance(down, ReflectConv2d):
                load_conv(down, f"encoder.down.{s_idx}.downsample.conv")

        load_gn(model.norm_out, "encoder.norm_out")
        load_conv(model.conv_out, "encoder.conv_out")
        load_conv(model.quant_conv, "quant_conv")
    return model


def verify_against_3d_reference(vae_path: Path, model_2d: VideoVaeEncoderSingleFrame):
    """Verify 2D T=1 encoder matches exact 3D CausalConv3d (zero temporal pad + reflect spatial pad) with cosine ~1.0."""
    torch.manual_seed(0)
    x5d = torch.randn(1, 3, 1, 128, 128)
    with torch.no_grad():
        y2d = model_2d(x5d)

        with safe_open(str(vae_path), framework="pt") as f:
            def c3d(x, prefix, stride=1, spad=(1, 1, 1, 1)):
                w = f.get_tensor(f"{prefix}.weight").float()
                b = f.get_tensor(f"{prefix}.bias").float()
                if any(spad):
                    x = F.pad(x, (*spad, 0, 0), mode="reflect")
                if w.shape[2] == 3:
                    x = F.pad(x, (0, 0, 0, 0, 2, 0), mode="constant", value=0.0)
                return F.conv3d(x, w, b, stride=(1, stride, stride))

            def gn3d(x, prefix):
                w = f.get_tensor(f"{prefix}.weight").float()
                b = f.get_tensor(f"{prefix}.bias").float()
                return F.group_norm(x.squeeze(2), 32, w, b, eps=1e-6).unsqueeze(2)

            h = c3d(x5d, "encoder.conv_in")
            for s in range(6):
                for b_idx in range(2):
                    p = f"encoder.down.{s}.block.{b_idx}"
                    r = c3d(F.silu(gn3d(h, f"{p}.norm1")), f"{p}.conv1")
                    r = c3d(F.silu(gn3d(r, f"{p}.norm2")), f"{p}.conv2")
                    if f"{p}.nin_shortcut.weight" in f.keys():
                        h = c3d(h, f"{p}.nin_shortcut", spad=(0, 0, 0, 0)) + r
                    else:
                        h = h + r
                if s < 4:
                    h = c3d(h, f"encoder.down.{s}.downsample.conv", stride=2, spad=(0, 1, 0, 1))
            h = c3d(F.silu(gn3d(h, "encoder.norm_out")), "encoder.conv_out")
            m = c3d(h, "quant_conv", spad=(0, 0, 0, 0))
            y3d = m.chunk(2, dim=1)[0]

        cos = F.cosine_similarity(y2d.flatten(), y3d.flatten(), dim=0).item()
        max_diff = (y2d - y3d).abs().max().item()
        print(f"[VERIFY 2D vs Exact 3D CausalConv3d] cosine={cos:.7f}, max_abs_diff={max_diff:.2e}", flush=True)
        assert cos > 0.99999, f"Encoder mismatch! cosine={cos}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mnn-convert", type=str, default="/Users/scsonic/miniconda3/bin/MNNConvert")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_exact_t1_encoder(args.vae)
    verify_against_3d_reference(args.vae, model)

    onnx_path = args.output_dir / "_tmp_video_vae_enc.onnx"
    mnn_path = args.output_dir / "video_vae_encoder.mnn"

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
        "--MNNModel", str(mnn_path), "--bizCode", "pih3",
        "--weightQuantBits", "8", "--weightQuantAsymmetric", "--weightQuantBlock", "128"
    ], check=True)
    onnx_path.unlink(missing_ok=True)
    print(f"[OK] {mnn_path} ({mnn_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
