import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=timesteps.device, dtype=torch.float32)
        * -(math.log(10000.0) / max(half - 1, 1))
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    """Small epsilon-parameterized DDPM UNet for 32x32 reproduction jobs."""

    def __init__(self, channels: int = 48, time_dim: int = 128):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(3, channels, 3, padding=1)
        self.down1 = ResBlock(channels, channels, time_dim)
        self.downsample1 = nn.Conv2d(channels, channels * 2, 4, stride=2, padding=1)
        self.down2 = ResBlock(channels * 2, channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(channels * 2, channels * 4, 4, stride=2, padding=1)
        self.mid1 = ResBlock(channels * 4, channels * 4, time_dim)
        self.mid2 = ResBlock(channels * 4, channels * 4, time_dim)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 4, stride=2, padding=1)
        self.up_block2 = ResBlock(channels * 4, channels * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1)
        self.up_block1 = ResBlock(channels * 2, channels, time_dim)
        self.out_norm = nn.GroupNorm(min(8, channels), channels)
        self.out = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(sinusoidal_embedding(t, self.time_dim))
        x0 = self.in_conv(x)
        d1 = self.down1(x0, temb)
        d2 = self.down2(self.downsample1(d1), temb)
        h = self.downsample2(d2)
        h = self.mid2(self.mid1(h, temb), temb)
        h = self.up2(h)
        h = self.up_block2(torch.cat([h, d2], dim=1), temb)
        h = self.up1(h)
        h = self.up_block1(torch.cat([h, d1], dim=1), temb)
        return self.out(F.silu(self.out_norm(h)))
