"""Small U-Net that predicts where the optimal path goes.

Input:  (B, 3, 64, 64)  channel 0 = map (1 = obstacle), 1 = start, 2 = goal
Output: (B, 1, 64, 64)  logits; apply torch.sigmoid for probabilities.

`encode_inputs` builds the 3-channel input from (map, start, goal), so training
and model/heatmap.py's CNNHeatmap encode samples the same way.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


def encode_inputs(maps: np.ndarray, starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(N, H, W) maps + (N, 2) start / goal (row, col) -> (N, 3, H, W) float32.

    Start and goal are one-hot cells; continuous points are floored to the cell
    that contains them (cell (r, c) covers [r, r+1) x [c, c+1)).
    """
    maps = np.asarray(maps)
    n, h, w = maps.shape
    x = np.zeros((n, 3, h, w), dtype=np.float32)
    x[:, 0] = maps
    idx = np.arange(n)
    for ch, pts in ((1, starts), (2, goals)):
        cells = np.floor(np.asarray(pts, dtype=float)).astype(int)
        x[idx, ch, cells[:, 0], cells[:, 1]] = 1.0
    return x


class ConvBlock(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2, same resolution."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Encoder-decoder; each level halves the resolution and doubles the channels.

    With depth=4 a 64x64 input reaches 4x4 at the bottleneck, where the receptive
    field covers the whole map, so the network can relate start and goal. Skip
    connections carry fine detail such as obstacle edges to the decoder.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32,
                 depth: int = 4, prior: float = 0.02) -> None:
        super().__init__()
        self.config = dict(in_channels=in_channels, out_channels=out_channels, base=base, depth=depth)
        widths = [base * 2 ** i for i in range(depth)]  # base=32: 32, 64, 128, 256

        self.encoders = nn.ModuleList()
        ch = in_channels
        for w in widths:
            self.encoders.append(ConvBlock(ch, w))
            ch = w
        # Max pooling keeps the single-pixel start/goal marks while downsampling.
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(ch, 2 * ch)
        ch *= 2

        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for w in reversed(widths):
            self.upsamplers.append(nn.ConvTranspose2d(ch, w, 2, stride=2))
            self.decoders.append(ConvBlock(2 * w, w))
            ch = w
        self.head = nn.Conv2d(ch, out_channels, 1)
        # Path cells are ~2% of a map; starting the output near that rate avoids
        # huge losses from "path everywhere" predictions in the first steps.
        nn.init.constant_(self.head.bias, math.log(prior / (1 - prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = 2 ** len(self.encoders)
        if x.shape[-1] % f or x.shape[-2] % f:
            raise ValueError(f"input size must be a multiple of {f}, got {tuple(x.shape[-2:])}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def load_unet(path: str | Path, device: str | torch.device = "cpu") -> UNet:
    """Rebuild a UNet from a checkpoint written by model/train.py (eval mode)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = UNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()
