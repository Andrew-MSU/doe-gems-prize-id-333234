"""Shared residual GroupNorm-SiLU U-Net architecture used by FaultSeg-100m, LidarSeg-20m, and ScarpNet-4m."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma > 6:
        f = int(2 ** math.floor(math.log2(sigma / 3)))
        xs = F.avg_pool2d(x, f, ceil_mode=True, count_include_pad=False)
        xs = gauss_blur(xs, sigma / f)
        return F.interpolate(xs, size=x.shape[-2:], mode="bilinear", align_corners=False)
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def norm(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(4 if ch < 32 else 8, ch)


class Block(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.n1 = norm(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.n2 = norm(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(x + y)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 6, base: int = 32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8, base * 12]
        self.stem = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1, bias=False), norm(base), nn.SiLU())
        self.enc = nn.ModuleList([Block(c) for c in chs[:-1]])
        self.down = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1, bias=False), norm(chs[i + 1]), nn.SiLU()) for i in range(4)]
        )
        self.mid = nn.Sequential(Block(chs[-1]), Block(chs[-1], 2), Block(chs[-1], 4))
        self.red = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(chs[i + 1] + chs[i], chs[i], 3, padding=1, bias=False), norm(chs[i]), nn.SiLU()) for i in range(4)]
        )
        self.dec = nn.ModuleList([Block(c) for c in chs[:-1]])
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for e, d in zip(self.enc, self.down):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = self.mid(x)
        for i in (3, 2, 1, 0):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](self.red[i](torch.cat([x, skips[i]], 1)))
        return self.head(x)
