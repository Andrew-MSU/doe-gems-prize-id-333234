#!/usr/bin/env python3
"""Mosaic cached 4 m USGS 3DEP lidar tiles onto the contest-aligned 20 m elevation grid (`elev20_dm.npy`)."""
from __future__ import annotations

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from gems_repro.config import DataPaths

DST_CRS = "EPSG:32611"
BLOCK = 256
F = 5
FINE = 4.0
MIN_PX = 13
_IDX = None


def tile_index(lidar_dir: str | os.PathLike) -> list[tuple[str, tuple[float, float, float, float]]]:
    idx = []
    for p in sorted(glob.glob(os.path.join(str(lidar_dir), "*.tif"))):
        with rasterio.open(p) as s:
            b = transform_bounds(s.crs, DST_CRS, *s.bounds, densify_pts=21)
        idx.append((p, b))
    return idx


def mosaic(idx, x0: float, y1: float, res: float, width: int, height: int | None = None) -> np.ndarray:
    height = width if height is None else height
    x1, y0 = x0 + res * width, y1 - res * height
    out = np.full((height, width), np.nan, "float32")
    for p, (bx0, by0, bx1, by1) in idx:
        if bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1:
            continue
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
            reproject(
                rasterio.band(s, 1), tmp, src_nodata=np.nan, dst_crs=DST_CRS, dst_nodata=np.nan,
                dst_transform=from_origin(x0 + c0 * res, y1 - r0 * res, res, res), resampling=Resampling.bilinear,
            )
        fill = np.isnan(sub) & np.isfinite(tmp)
        sub[fill] = tmp[fill]
    return out


def lidar_coverage_100m(elev20_path: str | os.PathLike, shape100: tuple[int, int] = (3730, 3292)) -> np.ndarray:
    """Compute fraction of 20 m cells with valid lidar per 100 m contest cell directly from `elev20_dm.npy`."""
    H, W = shape100
    elev = np.load(elev20_path, mmap_mode="r")
    cov = np.zeros((H, W), dtype=np.float32)
    for r0 in range(0, H, 373):
        r1 = min(r0 + 373, H)
        blk = (np.asarray(elev[r0 * F:r1 * F]) > 0).reshape(r1 - r0, F, W, F)
        cov[r0:r1] = blk.mean(axis=(1, 3))
    return cov


def _init(idx):
    global _IDX
    _IDX = idx


def _chunk(job):
    r0, c0, nr, nc, x0, y1 = job
    z = mosaic(_IDX, x0 + c0 * 100.0, y1 - r0 * 100.0, FINE, nc * 25, nr * 25)
    if not np.isfinite(z).any():
        return r0, c0, np.zeros((nr * F, nc * F), "uint16")
    z = z.reshape(nr * F, 5, nc * F, 5)
    ok = np.isfinite(z)
    cnt = ok.sum(axis=(1, 3))
    s = np.where(ok, z, 0.0).sum(axis=(1, 3), dtype="float64")
    m = s / np.maximum(cnt, 1)
    out = np.where(cnt >= MIN_PX, np.clip(np.round(m * 10.0), 1, 65535), 0).astype("uint16")
    return r0, c0, out


def build_lidar_tile_footprint_100m(lidar_dir: Path, known_tif: Path, out_cov_npy: Path) -> np.ndarray:
    """Rasterize 4 m lidar tile footprints onto the 100 m contest grid (`strand_coverage.py`)."""
    from rasterio import features
    from shapely.geometry import box

    with rasterio.open(known_tif) as s:
        k, tr, crs = s.read(1), s.transform, s.crs
    shapes = []
    for p in sorted(glob.glob(os.path.join(str(lidar_dir), "*.tif"))):
        with rasterio.open(p) as s:
            shapes.append((box(*transform_bounds(s.crs, crs, *s.bounds, densify_pts=21)), 1))
    cov = features.rasterize(shapes, out_shape=k.shape, transform=tr, fill=0, dtype="uint8") > 0
    out_cov_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_cov_npy, cov)
    return cov


def build_elev20(lidar_dir: Path, known_tif: Path, out_elev20: Path, workers: int = 5) -> None:
    with rasterio.open(known_tif) as s:
        ef = s.read(1)
        tr = s.transform
    H, W = ef.shape
    x0, y1 = tr.c, tr.f
    t0 = time.time()
    idx = tile_index(lidar_dir)
    jobs = []
    for r0 in range(0, H, BLOCK):
        for c0 in range(0, W, BLOCK):
            nr, nc = min(BLOCK, H - r0), min(BLOCK, W - c0)
            bx0, bx1, by1, by0 = x0 + c0 * 100.0, x0 + (c0 + nc) * 100.0, y1 - r0 * 100.0, y1 - (r0 + nr) * 100.0
            if any(not (t[2] <= bx0 or t[0] >= bx1 or t[3] <= by0 or t[1] >= by1) for _, t in idx):
                jobs.append((r0, c0, nr, nc, x0, y1))
    out_elev20.parent.mkdir(parents=True, exist_ok=True)
    elev = np.zeros((H * F, W * F), "uint16")
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(idx,)) as ex:
        for i, (r0, c0, out) in enumerate(ex.map(_chunk, jobs), 1):
            elev[r0 * F:r0 * F + out.shape[0], c0 * F:c0 * F + out.shape[1]] = out
            if i % 10 == 0 or i == len(jobs):
                print(f"  chunk {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    np.save(out_elev20, elev)
    np.save(out_elev20.parent / "known100.npy", ef.astype("int8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    paths = DataPaths.from_root(args.data_dir)
    build_lidar_tile_footprint_100m(paths.lidar4m_tiles_dir, paths.existing_faults_tif, paths.lidar_cov_100m_npy)
    build_elev20(paths.lidar4m_tiles_dir, paths.existing_faults_tif, paths.elev20_dm_npy, args.workers)


if __name__ == "__main__":
    main()
