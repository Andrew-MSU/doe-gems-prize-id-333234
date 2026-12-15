"""Deterministic geomorphic masks computed directly from competition `det_elev` and 20 m lidar (`elev20_dm.npy`).

Computes:
  1. `flat_ground` (basin floors: 11x11 mean slope < 5 m/100m, 3 rounds opening, 3-cell inset)
  2. `range_interior` (> 2 km from flat ground, 3-cell inset)
  3. `trench` (two-sided incised river gorges >= 5 m below opposite-side basin floors within 2 km, + 200 m rim)
"""
from __future__ import annotations

import os

import numpy as np
import rasterio
from scipy import ndimage as ndi


def compute_flat_and_interior_masks(
    known_tif: str | os.PathLike,
    features_tif: str | os.PathLike,
    window: int = 11,
    max_slope: float = 5.0,
    open_iters: int = 3,
    inset: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(flat_drawn_mask, range_interior_drawn_mask, flat_raw_class)` on `(3730, 3292)`."""
    with rasterio.open(known_tif) as s:
        ef = s.read(1)
    inside, known = ef >= 0, ef == 1
    with rasterio.open(features_tif) as s:
        idx = [k for k, d in enumerate(s.descriptions) if d and d.startswith("det_elev ")][0] + 1
        e = s.read(idx).astype("float64")
    bad = ~np.isfinite(e) | (e < -1e30)
    e = e[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))]
    gy, gx = np.gradient(e)
    slope = ndi.uniform_filter(np.hypot(gx, gy), window)
    flat_cls = (
        ndi.binary_opening((slope < max_slope) & inside, iterations=open_iters)
        if open_iters
        else ((slope < max_slope) & inside)
    )
    d_flat = ndi.distance_transform_edt(~flat_cls)

    cls_flat = (d_flat < 0.5) & inside
    flat_mask = ((ndi.distance_transform_edt(cls_flat) > inset) if inset > 0 else cls_flat.copy()) & inside & ~known

    cls_int = (d_flat >= 20.0) & inside
    interior_mask = ((ndi.distance_transform_edt(cls_int) > inset) if inset > 0 else cls_int.copy()) & inside & ~known

    return flat_mask, interior_mask, flat_cls


def _box_sums(a: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    H, W = a.shape
    pad = max(abs(r0), abs(r1), abs(c0), abs(c1)) + 1
    S = np.zeros((H + 2 * pad + 1, W + 2 * pad + 1), "float64")
    S[pad + 1:pad + 1 + H, pad + 1:pad + 1 + W] = a
    S = S.cumsum(axis=0).cumsum(axis=1)
    i, j = np.arange(H)[:, None] + pad, np.arange(W)[None, :] + pad
    return S[i + r1 + 1, j + c1 + 1] - S[i + r0, j + c1 + 1] - S[i + r1 + 1, j + c0] + S[i + r0, j + c0]


def compute_incised_trench_mask(
    known_tif: str | os.PathLike,
    flat_drawn_mask: np.ndarray,
    elev20_path: str | os.PathLike,
    radius: int = 20,
    min_flat: float = 0.2,
    depth: float = 5.0,
    min_px: int = 25,
    rim: int = 2,
) -> np.ndarray:
    """Two-sided incised river gorge mask (`part_trenches_cut_into_the_basin_floor.tif`)."""
    with rasterio.open(known_tif) as s:
        ef = s.read(1)
    valid, known = ef >= 0, ef == 1
    H, W = ef.shape

    E = np.load(elev20_path, mmap_mode="r")
    z, n = np.zeros((H, W), "float32"), np.zeros((H, W), "float32")
    for r0 in range(0, H, 373):
        r1 = min(r0 + 373, H)
        blk = np.asarray(E[r0 * 5:r1 * 5]).astype("float32").reshape(r1 - r0, 5, W, 5)
        ok = blk > 0
        z[r0:r1], n[r0:r1] = (blk * ok).sum(axis=(1, 3)), ok.sum(axis=(1, 3))
    z100 = np.where(n >= 13, z / np.maximum(n, 1) * 0.1, np.nan).astype("float32")

    flat_full = flat_drawn_mask | (known & ndi.binary_dilation(flat_drawn_mask, np.ones((3, 3), bool), iterations=3))
    R = radius
    have = np.isfinite(z100)
    f = (flat_full & have).astype("float64")
    fz = np.where(f > 0, z100, 0.0).astype("float64")
    n_all = _box_sums(f, -R, R, -R, R)
    floor = _box_sums(fz, -R, R, -R, R) / np.maximum(n_all, 1e-9)
    below = np.where(n_all > 0, floor - z100, np.nan).astype("float32")

    m = (
        valid & ~flat_full & have
        & (_box_sums(flat_full.astype("float64"), -R, R, -R, R) / (2 * R + 1) ** 2 >= min_flat)
        & (below >= depth)
    )
    for r0, r1, c0, c1 in ((-R, -1, -R, R), (1, R, -R, R), (-R, R, -R, -1), (-R, R, 1, R)):
        nh = _box_sums(f, r0, r1, c0, c1)
        m &= (nh / (R * (2 * R + 1)) >= min_flat / 2) & (_box_sums(fz, r0, r1, c0, c1) / np.maximum(nh, 1e-9) - z100 >= depth)

    lab, n_comp = ndi.label(m, np.ones((3, 3)))
    if n_comp > 0:
        size = ndi.sum(m, lab, np.arange(1, n_comp + 1))
        keep = np.zeros(n_comp + 1, bool)
        keep[1:] = size >= min_px
        m = keep[lab]
    out = (ndi.binary_dilation(m, np.ones((3, 3), bool), iterations=rim) if rim else m) & valid & ~flat_full & ~known
    return out
