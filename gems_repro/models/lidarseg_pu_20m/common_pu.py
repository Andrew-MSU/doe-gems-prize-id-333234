"""Shared 16-channel rotation-invariant feature graph, U-Net, and data loader for `PU_Sharp`."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from gems_repro.models.faultseg_100m.unet import UNet, gauss_blur

RES = 20.0
CELLS = 5
BLOCK100 = 256
DOG_M = (40.0, 120.0, 360.0, 1080.0)
DOG_SCALE = (1.25, 4.0, 12.0, 36.0)
CTX_CH = 6
IN_CH = 9 + CTX_CH + 1  # 16 channels
PAD = 96
LOGIT_LO, LOGIT_HI = -8.0, 8.0
POS, NEG = 1, 2


def fold_map100(shape: tuple[int, int], k: int = 4) -> np.ndarray:
    r, c = np.indices(shape)
    return (((r // BLOCK100) * 7919 + (c // BLOCK100) * 104729) % k).astype("int8")


def encode(logit: np.ndarray) -> np.ndarray:
    v = 1 + 254 * (np.clip(logit, LOGIT_LO, LOGIT_HI) - LOGIT_LO) / (LOGIT_HI - LOGIT_LO)
    return np.where(np.isfinite(logit), np.round(v), 0).astype("uint8")


def grad_xy(s: torch.Tensor, res: float) -> tuple[torch.Tensor, torch.Tensor]:
    sp = F.pad(s, (1, 1, 1, 1), mode="replicate")
    gx = (sp[:, :, 1:-1, 2:] - sp[:, :, 1:-1, :-2]) / (2.0 * res)
    gy = (sp[:, :, 2:, 1:-1] - sp[:, :, :-2, 1:-1]) / (2.0 * res)
    return gx, gy


def terrain_and_ctx_channels(z: torch.Tensor, valid: torch.Tensor, ctx_in: torch.Tensor, res: float = RES) -> torch.Tensor:
    """Compute all 16 rotation- and flip-equivariant 20 m + 1 m + 100 m channels on GPU/CPU."""
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        vf = valid.float()
        chans = [torch.asinh((z - gauss_blur(z, m / res)) / sc) for m, sc in zip(DOG_M, DOG_SCALE)]

        gx0, gy0 = grad_xy(z, res)
        chans.append(torch.log1p(10.0 * torch.sqrt(gx0 * gx0 + gy0 * gy0 + 1e-12)))

        s50 = gauss_blur(z, 2.5)
        gx, gy = grad_xy(s50, res)
        gxx, gxy = grad_xy(gx, res)
        gyx, gyy = grad_xy(gy, res)
        gxy_sym = 0.5 * (gxy + gyx)
        gn2 = gx * gx + gy * gy + 1e-6
        dnn = (gx * gx * gxx + 2.0 * gx * gy * gxy_sym + gy * gy * gyy) / gn2
        dtt = (gxx + gyy) - dnn
        chans.append(torch.asinh(dnn / 0.004))
        chans.append(torch.asinh(dtt / 0.004))

        s240 = gauss_blur(z, 12.0)
        rx, ry = grad_xy(s240, res)
        gn = torch.sqrt(gn2)
        cross_contour = torch.abs((-gy * rx + gx * ry) / gn)
        chans.append(torch.asinh(cross_contour / 0.015))

        s40 = gauss_blur(z, 1.5)
        z_max = F.max_pool2d(s40, kernel_size=7, stride=1, padding=3)
        z_min = -F.max_pool2d(-s40, kernel_size=7, stride=1, padding=3)
        asym = (s40 - z_min) - (z_max - s40)
        chans.append(torch.asinh(asym / 2.5))

        terr_in = torch.cat(chans, dim=1)[:, :, PAD:-PAD, PAD:-PAD]
        vin = vf[:, :, PAD:-PAD, PAD:-PAD]
        return torch.cat([terr_in * vin, ctx_in.float(), vin], dim=1)


class DataPU:
    """20 m elevation, 100 m 6-channel context, and optional 20 m scarp-snapped PU training labels."""

    def __init__(
        self,
        elev20_path: Path,
        ef100: np.ndarray,
        ctx100: np.ndarray,
        flat100: np.ndarray | None = None,
        code20: np.ndarray | None = None,
        folds: int = 4,
    ):
        self.elev = np.load(elev20_path, mmap_mode="r")
        self.H100, self.W100 = ef100.shape
        self.H, self.W = self.elev.shape
        assert (self.H, self.W) == (self.H100 * CELLS, self.W100 * CELLS)
        self.ctx100 = ctx100
        self.flat100 = flat100 if flat100 is not None else np.zeros(ef100.shape, bool)
        self.code20 = code20
        self.known100 = ef100 == 1
        self.inside = ef100 >= 0
        self.cov = np.zeros(ef100.shape, "float32")
        for r in range(0, self.H100, 373):
            e = np.asarray(self.elev[r * CELLS:min(r + 373, self.H100) * CELLS]) > 0
            self.cov[r:r + 373] = e.reshape(-1, CELLS, self.W100, CELLS).mean(axis=(1, 3))
        self.fm = fold_map100(ef100.shape, folds)
        self.folds = folds
        if code20 is not None:
            self.pos100_any = ((code20 & POS) > 0).reshape(self.H100, CELLS, self.W100, CELLS).any(axis=(1, 3))
        else:
            self.pos100_any = self.known100

    def window(self, r0: int, c0: int, h: int, w: int, pad: int = PAD):
        ra, rb, ca, cb = r0 - pad, r0 + h + pad, c0 - pad, c0 + w + pad
        out = np.zeros((rb - ra, cb - ca), "uint16")
        sa, sb, ta, tb = max(ra, 0), min(rb, self.H), max(ca, 0), min(cb, self.W)
        if sb > sa and tb > ta:
            out[sa - ra:sb - ra, ta - ca:tb - ca] = self.elev[sa:sb, ta:tb]
        valid = out > 0
        z = out.astype("float32") * 0.1
        med = float(np.median(z[valid])) if valid.any() else 0.0
        z = np.where(valid, z - med, 0.0).astype("float32")

        r100_a = max(r0 // CELLS - 1, 0)
        r100_b = min((r0 + h + CELLS - 1) // CELLS + 1, self.H100)
        c100_a = max(c0 // CELLS - 1, 0)
        c100_b = min((c0 + w + CELLS - 1) // CELLS + 1, self.W100)
        patch100 = torch.from_numpy(self.ctx100[:, r100_a:r100_b, c100_a:c100_b].astype("float32"))[None]
        up20 = F.interpolate(patch100, scale_factor=CELLS, mode="bilinear", align_corners=False)[0].numpy()

        ctx_win = np.zeros((CTX_CH, h, w), dtype="float32")
        up_r0, up_c0 = r100_a * CELLS, c100_a * CELLS
        ir0, ir1 = max(r0, up_r0), min(r0 + h, up_r0 + up20.shape[1])
        ic0, ic1 = max(c0, up_c0), min(c0 + w, up_c0 + up20.shape[2])
        if ir1 > ir0 and ic1 > ic0:
            ctx_win[:, ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0] = up20[:, ir0 - up_r0:ir1 - up_r0, ic0 - up_c0:ic1 - up_c0]
        return z, valid, ctx_win

    def labels(self, r0: int, c0: int, h: int, w: int) -> np.ndarray:
        assert self.code20 is not None
        out = np.zeros((h, w), dtype="uint8")
        sa, sb = max(r0, 0), min(r0 + h, self.H)
        ta, tb = max(c0, 0), min(c0 + w, self.W)
        if sb > sa and tb > ta:
            out[sa - r0:sb - r0, ta - c0:tb - c0] = self.code20[sa:sb, ta:tb]
        return out
