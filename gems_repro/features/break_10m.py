#!/usr/bin/env python3
"""Build the contest-aligned 10 m lidar profile-curvature, slope, and uphill-direction field (`break_10m.tif`)."""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy import ndimage as ndi

from gems_repro.config import DataPaths
from gems_repro.features.lidar_20m import mosaic, tile_index

RES = 10.0
SUB = 10
BLOCK = 256
MARGIN = 40
SIG1, SIG2 = 1.0, 3.0
NODATA = -32768


def profile_curvature(z: np.ndarray, sigma_px: float):
    zs = ndi.gaussian_filter(z, sigma_px, mode="nearest")
    gy, gx = np.gradient(zs, RES)
    gyy, _ = np.gradient(gy, RES)
    gxy, gxx = np.gradient(gx, RES)
    g2 = gx * gx + gy * gy
    kp = (gxx * gx * gx + 2 * gxy * gx * gy + gyy * gy * gy) / (g2 + 1e-8)
    return kp, gx, gy, np.sqrt(g2)


def _do_block(job):
    r0, c0, idx, x_org, y_org = job
    n = BLOCK * SUB + 2 * MARGIN
    x0 = x_org + c0 * 100.0 - MARGIN * RES
    y1 = y_org - r0 * 100.0 + MARGIN * RES
    z = mosaic(idx, x0, y1, RES, n, n)
    fin = np.isfinite(z)
    if fin.mean() < 0.01:
        return r0, c0, None
    zf = np.where(fin, z, np.nanmedian(z))
    bad = ndi.binary_dilation(~fin, iterations=6)
    kp10, _, _, slope = profile_curvature(zf, SIG1)
    kp30, gx, gy, _ = profile_curvature(zf, SIG2)
    updir = np.degrees(np.arctan2(gx, -gy))
    out = np.empty((4, n, n), np.int16)
    out[0] = np.clip(np.rint(kp10 * 1e5), -32000, 32000)
    out[1] = np.clip(np.rint(kp30 * 1e5), -32000, 32000)
    out[2] = np.clip(np.rint(slope * 1e3), 0, 32000)
    out[3] = np.rint(updir * 10)
    out[:, bad] = NODATA
    return r0, c0, out[:, MARGIN:-MARGIN, MARGIN:-MARGIN]


def build_break_10m(lidar_dir: Path, known_tif: Path, out_tif: Path, workers: int = 4) -> None:
    with rasterio.open(known_tif) as s:
        k, tr, crs = s.read(1), s.transform, s.crs
    valid = k >= 0
    rows, cols = k.shape
    idx = tile_index(lidar_dir)
    jobs = [
        (r0, c0, idx, tr.c, tr.f)
        for r0 in range(0, rows, BLOCK)
        for c0 in range(0, cols, BLOCK)
        if valid[r0:r0 + BLOCK, c0:c0 + BLOCK].any()
    ]
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(
        driver="GTiff", height=rows * SUB, width=cols * SUB, count=4, dtype="int16", crs=crs,
        transform=from_origin(tr.c, tr.f, RES, RES), nodata=NODATA, compress="deflate", predictor=2,
        tiled=True, blockxsize=512, blockysize=512, BIGTIFF="YES",
    )
    t0 = time.time()
    with rasterio.open(out_tif, "w", **prof) as dst, ThreadPoolExecutor(workers) as ex:
        dst.descriptions = ("kp fine x1e5", "kp coarse x1e5", "slope x1e3", "updir deg x10")
        for i, (r0, c0, out) in enumerate(ex.map(_do_block, jobs), 1):
            if out is not None:
                h = min(BLOCK, rows - r0) * SUB
                w = min(BLOCK, cols - c0) * SUB
                dst.write(out[:, :h, :w], window=Window(c0 * SUB, r0 * SUB, w, h))
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} blocks ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    paths = DataPaths.from_root(args.data_dir)
    build_break_10m(paths.lidar4m_tiles_dir, paths.existing_faults_tif, paths.break_10m_tif, args.workers)


if __name__ == "__main__":
    main()
