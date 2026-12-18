"""The emulator network: a depth-4 U-Net with two output heads.

The residual heads carry the residual formulation of the paper,
LST = T_a + dT and L_in = L_sky + dL. The absolute heads predict both
directly. The layer layout and parameter names match the trained checkpoints.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DT_SCALE = 30.0      # K, scale of the LST head
LW_SCALE = 500.0     # W m-2, scale of the L_in head


class DoubleConv(nn.Module):
    """(3x3 convolution, batch normalization, ReLU) twice."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int | None = None):
        super().__init__()
        mid_ch = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """2x2 max pooling, then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    """Bilinear upsampling by 2, concatenation with the skip connection,
    then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[-2:] != skip.shape[-2:]:
            dy = skip.size(-2) - x.size(-2)
            dx = skip.size(-1) - x.size(-1)
            x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class LSTNet(nn.Module):
    """Depth-4 U-Net with a head for LST and a head for L_in.

    Input channels listed in drop_channels are set to zero inside the
    network (the standalone emulator has no radiation inputs)."""

    def __init__(self, in_ch: int, base: int = 32, heads: str = "residual",
                 drop_channels=()):
        super().__init__()
        if heads not in ("residual", "absolute"):
            raise ValueError(heads)
        self.heads = heads
        b = base
        self.inc = DoubleConv(in_ch, b)
        self.down1, self.down2 = Down(b, 2 * b), Down(2 * b, 4 * b)
        self.down3, self.down4 = Down(4 * b, 8 * b), Down(8 * b, 8 * b)
        self.up1, self.up2 = Up(16 * b, 4 * b), Up(8 * b, 2 * b)
        self.up3, self.up4 = Up(4 * b, b), Up(2 * b, b)
        self.head_t = nn.Conv2d(b, 1, 1)
        self.head_l = nn.Conv2d(b, 1, 1)
        mask = torch.ones(1, in_ch, 1, 1)
        for c in drop_channels:
            mask[0, c] = 0.0
        self.register_buffer("in_mask", mask, persistent=False)
        self.drop_channels = list(drop_channels)

    def forward(self, x: torch.Tensor, ta: torch.Tensor,
                lsky: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x (B, C, H, W), ta (B,) in deg C, lsky (B, H, W) in W m-2.
        Returns LST [deg C] and L_in [W m-2], both (B, H, W)."""
        xin = x * self.in_mask if self.drop_channels else x
        s1 = self.inc(xin)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        h = self.down4(s4)
        h = self.up4(self.up3(self.up2(self.up1(h, s4), s3), s2), s1)
        rt = self.head_t(h)[:, 0].float() * DT_SCALE
        rl = self.head_l(h)[:, 0].float() * LW_SCALE
        if self.heads == "residual":
            return ta.view(-1, 1, 1) + rt, lsky + rl
        return rt, rl


def pad16(x: torch.Tensor):
    """Pads the last two dimensions to a multiple of 16 (replicate)."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, H, W


def load_model(path: str, device: torch.device):
    """Loads a released model. Returns (model in eval mode, config dict).

    A released file holds the weights and a config with the channel list, the
    head type, the history flag, the L_sky source and the hidden channels.
    It is loaded with weights_only=True, so no code in the file can run."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" not in ck or "config" not in ck:
        raise SystemExit(f"{path} is not a released model file")
    cfg = dict(ck["config"])
    names = cfg["channels"]
    drop_idx = [names.index(d) for d in cfg["drop_inputs"]]
    model = LSTNet(len(names), cfg["base"], cfg["heads"], drop_idx)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg
