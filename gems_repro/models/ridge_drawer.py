"""Hessian across-ridge non-maximum suppression and hysteresis skeletonization (`draw_lines` & `build_line_probe`)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def ridge_mask(p: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Pixels that are local maxima of `p` across the local ridge direction (most negative Hessian eigenvalue)."""
    s = ndi.gaussian_filter(p, sigma)
    gyy = ndi.gaussian_filter(p, sigma, order=(2, 0))
    gxx = ndi.gaussian_filter(p, sigma, order=(0, 2))
    gxy = ndi.gaussian_filter(p, sigma, order=(1, 1))
    tmp = np.sqrt(((gxx - gyy) / 2) ** 2 + gxy ** 2)
    lam = (gxx + gyy) / 2 - tmp
    vx, vy = gxy, lam - gxx
    flat = (np.abs(vx) + np.abs(vy)) < 1e-12
    vx = np.where(flat, 1.0, vx)
    n = np.hypot(vx, vy)
    vx, vy = vx / n, vy / n
    rr, cc = np.indices(p.shape)
    a = ndi.map_coordinates(s, [rr + vy, cc + vx], order=1, mode="nearest")
    b = ndi.map_coordinates(s, [rr - vy, cc - vx], order=1, mode="nearest")
    return (s >= a) & (s >= b) & (lam < 0)


def draw_ridges(p: np.ndarray, lo: float, hi: float, allow: np.ndarray, min_px: int = 5) -> np.ndarray:
    """Hysteresis-thresholded, 3x3-closed, 8-connected 1-px skeleton ridges."""
    cand = ridge_mask(p) & (p >= lo) & allow
    cand = skeletonize(ndi.binary_closing(cand, np.ones((3, 3), dtype=bool)) & (p >= lo) & allow)
    lab, n = ndi.label(cand, np.ones((3, 3), dtype=bool))
    if n == 0:
        return cand
    mx = ndi.maximum(p, lab, np.arange(1, n + 1))
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    good = np.zeros(n + 1, dtype=bool)
    good[1:] = (mx >= hi) & (size >= min_px)
    return good[lab]


def extract_model_lines(
    oof_logit: np.ndarray,
    known: np.ndarray,
    valid: np.ndarray,
    *,
    target_px: int = 12100,
    level: float | None = None,
    dead_zone: float = 10.0,
    lo_ratio: float = 0.6,
    min_px: int = 5,
    dk: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Reproduce `build_line_probe.py` thin ridge extraction from an out-of-fold logit raster."""
    have = np.isfinite(oof_logit) & valid
    p = np.where(have, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(oof_logit), -40.0, 40.0))), 0.0).astype("float32")
    if dk is None:
        dk = ndi.distance_transform_edt(~known)
    allow = have & ~known & (dk > dead_zone)

    if level is not None:
        m = draw_ridges(p, lo_ratio * level, level, allow, min_px)
        return m, float(level)

    lo_hi, hi_hi = 0.02, 0.98
    best = None
    for _ in range(18):
        hi = (lo_hi + hi_hi) / 2.0
        m = draw_ridges(p, lo_ratio * hi, hi, allow, min_px)
        n = int(m.sum())
        if best is None or abs(n - target_px) < abs(best[1] - target_px):
            best = (hi, n, m)
        if n > target_px:
            lo_hi = hi
        else:
            hi_hi = hi
    assert best is not None
    return best[2], float(best[0])
