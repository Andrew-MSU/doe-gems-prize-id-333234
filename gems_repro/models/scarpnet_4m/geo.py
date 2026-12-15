"""Lidar tile access shared by the scarp model's data, training and inference code.

Self-contained on purpose: the same file runs on this machine and in Colab.
"""
import glob
import os

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

DST_CRS = "EPSG:32611"


def tile_index(lidar_dir):
    """[(path, bounds in EPSG:32611)] for every cached tile."""
    idx = []
    for p in sorted(glob.glob(os.path.join(lidar_dir, "*.tif"))):
        with rasterio.open(p) as s:
            b = transform_bounds(s.crs, DST_CRS, *s.bounds, densify_pts=21)
        idx.append((p, b))
    return idx


def mosaic(idx, x0, y1, res, width, height=None):
    """Elevation on a north-up grid with upper-left corner (x0, y1); NaN where no tile has data."""
    height = width if height is None else height
    x1, y0 = x0 + res * width, y1 - res * height
    dst_tr = from_origin(x0, y1, res, res)
    out = np.full((height, width), np.nan, "float32")
    for p, (bx0, by0, bx1, by1) in idx:
        if bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1:
            continue
        # warp each tile only into the part of the grid it can touch
        c0 = max(0, int(np.floor((bx0 - x0) / res)) - 2)
        c1 = min(width, int(np.ceil((bx1 - x0) / res)) + 2)
        r0 = max(0, int(np.floor((y1 - by1) / res)) - 2)
        r1 = min(height, int(np.ceil((y1 - by0) / res)) + 2)
        if c1 <= c0 or r1 <= r0:
            continue
        sub = out[r0:r1, c0:c1]
        if not np.isnan(sub).any():
            continue
        tmp = np.full(sub.shape, np.nan, "float32")
        with rasterio.open(p) as s:
            reproject(rasterio.band(s, 1), tmp, src_nodata=np.nan, dst_crs=DST_CRS, dst_nodata=np.nan,
                      dst_transform=from_origin(x0 + c0 * res, y1 - r0 * res, res, res), resampling=Resampling.bilinear)
        fill = np.isnan(sub) & np.isfinite(tmp)
        sub[fill] = tmp[fill]
    return out


def fold_of(x, y, block_m=25000.0, n_folds=5):
    """Spatial fold of a point: 25 km blocks, so neighbouring lines stay in one fold."""
    bx, by = int(np.floor(x / block_m)), int(np.floor(y / block_m))
    return int((bx * 7919 + by * 104729) % n_folds)
