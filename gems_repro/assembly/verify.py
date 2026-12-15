"""DrivenData GeoTIFF submission format, constraint, and SHA-256 checksum verifier."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import rasterio

from gems_repro import TARGET_PIXELS, TARGET_SHA256
from gems_repro.io_utils import GRID_EPSG, GRID_H, GRID_W, sha256_file


def verify_submission_geotiff(
    sub_tif: str | os.PathLike,
    known_tif: str | os.PathLike,
    flat_mask: np.ndarray | None = None,
    trench_mask: np.ndarray | None = None,
    *,
    expect_exact_id333234: bool = True,
) -> dict:
    """Validate every DrivenData GEMS GeoTIFF invariant and optional exact SHA-256 reproduction."""
    sub_p = Path(sub_tif)
    assert sub_p.exists(), f"Missing output GeoTIFF: {sub_p}"

    with rasterio.open(known_tif) as sk:
        k_arr = sk.read(1)
        k_tr, k_crs = sk.transform, sk.crs

    with rasterio.open(sub_p) as sr:
        pr = sr.profile
        arr = sr.read(1)
        s_tr, s_crs = sr.transform, sr.crs

    assert pr["driver"] == "GTiff", f"Invalid driver: {pr['driver']}"
    assert pr["dtype"] == "float32", f"Invalid dtype: {pr['dtype']}"
    assert pr["width"] == GRID_W and pr["height"] == GRID_H and pr["count"] == 1, f"Invalid shape: {pr}"
    assert s_crs is not None and s_crs.to_epsg() == GRID_EPSG and s_crs == k_crs, f"CRS mismatch: {s_crs}"
    assert s_tr == k_tr, f"Affine transform mismatch: {s_tr} != {k_tr}"
    assert pr["nodata"] is not None and np.isnan(pr["nodata"]), f"Nodata must be NaN, got {pr['nodata']}"
    assert str(pr.get("compress", "")).lower() == "deflate", f"Compression must be deflate, got {pr.get('compress')}"

    uniq = set(np.unique(arr).tolist())
    assert uniq.issubset({0.0, 1.0}), f"Raster values must be strictly in {{0.0, 1.0}}, found {uniq}"
    assert (arr[k_arr == 1] == 0.0).all(), "Predicted non-zero pixel on known fault!"
    assert (arr[k_arr < 0] == 0.0).all(), "Predicted non-zero pixel outside study boundary!"

    pred = arr > 0.5
    if trench_mask is not None:
        assert int((pred & trench_mask).sum()) == 0, "Predicted pixel inside incised river trench mask!"
    if flat_mask is not None:
        assert int((pred & flat_mask).sum()) == 0, "Predicted pixel on flat basin floor!"

    px = int(pred.sum())
    sha = sha256_file(sub_p)
    if expect_exact_id333234:
        assert px == TARGET_PIXELS, f"Pixel count {px} != expected {TARGET_PIXELS}"
        assert sha == TARGET_SHA256, f"SHA-256 {sha} != expected {TARGET_SHA256}"

    return {
        "file": str(sub_p),
        "bytes": sub_p.stat().st_size,
        "pixels": px,
        "sha256": sha,
        "exact_id333234_match": (px == TARGET_PIXELS and sha == TARGET_SHA256),
    }
