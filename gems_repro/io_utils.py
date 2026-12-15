"""GeoTIFF I/O, checksum, and DrivenData competition format utilities."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import rasterio

GRID_H = 3730
GRID_W = 3292
GRID_EPSG = 32611
G_HIDDEN_EQUIV = 12108.0


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_known(known_tif: str | os.PathLike):
    """Read `existing_faults.tif` (-1 outside study area, 0 background, 1 known fault)."""
    with rasterio.open(known_tif) as src:
        arr = src.read(1)
        prof = src.profile.copy()
        tr = src.transform
        crs = src.crs
    assert arr.shape == (GRID_H, GRID_W), f"Unexpected grid shape: {arr.shape}"
    assert crs is not None and crs.to_epsg() == GRID_EPSG, f"Unexpected CRS: {crs}"
    known = arr == 1
    valid = arr >= 0
    return known, valid, prof, tr


def read_mask(tif_path: str | os.PathLike) -> np.ndarray:
    """Read a binary GeoTIFF prediction or mask as boolean `(3730, 3292)`."""
    with rasterio.open(tif_path) as src:
        arr = src.read(1)
    return np.isfinite(arr) & (arr > 0.5)


def write_newonly(out_path: str | os.PathLike, mask: np.ndarray, ref_profile: dict) -> str:
    """Write a DrivenData-compliant float32 `{0.0, 1.0}` deflate GeoTIFF with `NaN` nodata tag."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prof = ref_profile.copy()
    prof.update(driver="GTiff", count=1, dtype="float32", nodata=float("nan"), compress="deflate")
    with rasterio.open(out_p, "w", **prof) as dst:
        dst.write(np.asarray(mask, dtype=bool).astype("float32"), 1)
    return sha256_file(out_p)
