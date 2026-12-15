#!/usr/bin/env python3
"""Full-resolution (1 m) USGS 3DEP lidar scarp features aggregated to the GEMS 100 m grid.

Streams the 894 public USGS 3DEP 1 m lidar tiles listed in the competition's `tnm_items.json`,
warps each bilinearly onto a 1 m `EPSG:32611` grid snapped to the 100 m contest cells, computes
multi-baseline scarp height (`scarp_h_p99`), 8 m slope break (`brk_b8_p99`), and gradient orientation
coherence (`coherence`), checkpoints per tile, and mosaics onto the `3730 x 3292` contest grid.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import scipy.ndimage as snd
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from gems_repro.config import DataPaths
from gems_repro.features.fetch_external import extract_urls_from_tnm_items

GX0, GY0, RES, NR, NC = 243350.0, 4508550.0, 100.0, 3730, 3292
CRS = "EPSG:32611"
CORE, HALO = 1000, 140
USED_3BANDS = ("scarp_h_p99", "brk_b8_p99", "coherence")

try:
    import cupy as cp
    import cupyx.scipy.ndimage as cnd
    cp.zeros(1).sum()
    GPU = True
except Exception:
    GPU = False


def _xp_nd():
    return (cp, cnd) if GPU else (np, snd)


def _np(a):
    return cp.asnumpy(a) if GPU else np.asarray(a)


def _smooth_grad(z, sigma, xp, nd):
    f = max(1, int(sigma // 2))
    if f > 1:
        h, w = z.shape
        zd = z[:h - h % f, :w - w % f].reshape(h // f, f, w // f, f).mean((1, 3))
        zs = nd.gaussian_filter(zd, sigma / f, mode="nearest")
        gy, gx = xp.gradient(zs, float(f))
        up = lambda a: xp.pad(xp.repeat(xp.repeat(a, f, 0), f, 1), ((0, h - a.shape[0] * f), (0, w - a.shape[1] * f)), mode="edge")
        return up(gy), up(gx)
    zs = nd.gaussian_filter(z, sigma, mode="nearest")
    return xp.gradient(zs)


def _p99_reduce(a, valid, xp):
    R, C = a.shape[0] // 100, a.shape[1] // 100
    blk = lambda x: x.reshape(R, 100, C, 100).transpose(0, 2, 1, 3).reshape(R, C, 10000)
    A, V = blk(a), blk(valid)
    n = V.sum(-1).astype(xp.float32)
    As = xp.where(V, A, -xp.inf).astype(xp.float32)
    S = xp.sort(As, -1) if GPU else np.partition(As, [9899], -1)
    full = n >= 10000
    p99 = S[..., 9899]
    if not bool(full.all()):
        idx = xp.nonzero(~full)
        Ss = xp.sort(As[idx], -1)
        k = n[idx].astype(xp.int64)
        pos = 10000 - k + xp.floor(0.99 * xp.maximum(k - 1, 0)).astype(xp.int64)
        p99 = p99.copy()
        p99[idx] = xp.take_along_axis(Ss, xp.clip(pos, 0, 9999)[:, None], -1)[:, 0]
    return xp.where(n > 0, p99, 0.0), n


def process_tile_3bands(tile_path: str | os.PathLike) -> dict | None:
    """Compute `(scarp_h_p99, brk_b8_p99, coherence, coverage)` at 100 m from one 1 m lidar tile."""
    xp, nd = _xp_nd()
    with rasterio.open(tile_path) as s:
        b = transform_bounds(s.crs, CRS, *s.bounds, densify_pts=21)
    c0, c1 = max(0, int(math.floor((b[0] - GX0) / RES))), min(NC, int(math.ceil((b[2] - GX0) / RES)))
    r0, r1 = max(0, int(math.floor((GY0 - b[3]) / RES))), min(NR, int(math.ceil((GY0 - b[1]) / RES)))
    if r1 <= r0 or c1 <= c0:
        return None
    h, w = r1 - r0, c1 - c0
    H, W = h * 100, w * 100
    tr = Affine(1.0, 0, GX0 + c0 * RES, 0, -1.0, GY0 - r0 * RES)
    out = np.zeros((4, h, w), np.float32)

    with rasterio.open(tile_path) as src:
        nod = src.nodata
        with WarpedVRT(
            src, crs=CRS, transform=tr, width=W, height=H, resampling=Resampling.bilinear,
            src_nodata=nod, nodata=np.nan, dtype="float32", warp_mem_limit=512, num_threads="ALL_CPUS",
        ) as vrt:
            for s0 in range(0, H, CORE):
                s1 = min(H, s0 + CORE)
                a0, a1 = max(0, s0 - HALO), min(H, s1 + HALO)
                z = vrt.read(1, window=Window(0, a0, W, a1 - a0)).astype(np.float32)
                if nod is not None:
                    z[z == nod] = np.nan
                z[(z < -500) | (z > 6000)] = np.nan
                val = np.isfinite(z)
                core = slice(s0 - a0, s0 - a0 + (s1 - s0))
                if not val[core].any():
                    continue
                zf = np.where(val, z, 0).astype(np.float32)
                if not val.all():
                    num = snd.gaussian_filter(zf, 16)
                    den = snd.gaussian_filter(val.astype(np.float32), 16)
                    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nanmean(z))
                    zf = np.where(val, z, fill).astype(np.float32)
                    vcore = ~snd.binary_dilation(~val, iterations=4)
                else:
                    vcore = val
                zg, vg = xp.asarray(zf), xp.asarray(vcore[core])
                rr = slice(s0 // 100, s1 // 100)

                # 1) Gradient orientation coherence
                gy1, gx1 = _smooth_grad(zg, 1.0, xp, nd)
                gx_c, gy_c = gx1[core], gy1[core]
                R_blk = gx_c.shape[0] // 100
                blk = lambda x: x.reshape(R_blk, 100, w, 100).transpose(0, 2, 1, 3).reshape(R_blk, w, 10000)
                c2 = blk(xp.where(vg, gx_c * gx_c - gy_c * gy_c, 0)).sum(-1)
                s2 = blk(xp.where(vg, 2 * gx_c * gy_c, 0)).sum(-1)
                en = blk(xp.where(vg, gx_c * gx_c + gy_c * gy_c, 0)).sum(-1)
                coh = xp.where(en > 1e-9, xp.hypot(c2, s2) / xp.maximum(en, 1e-9), 0.0)
                out[2, rr] = _np(coh)

                # 2) Multi-baseline scarp height & 8 m slope break
                best_h = xp.zeros_like(zg)
                brk_b8_arr = None
                for b_m in (2, 4, 8, 16, 32):
                    gy_b, gx_b = _smooth_grad(zg, b_m / 2.0, xp, nd)
                    sb = xp.hypot(gx_b, gy_b)
                    gy_r, gx_r = _smooth_grad(zg, min(4 * b_m, 64) / 2.0, xp, nd)
                    sr = xp.hypot(gx_r, gy_r)
                    brk = sb - sr
                    if b_m == 8:
                        brk_b8_arr = brk
                    best_h = xp.maximum(best_h, xp.maximum(brk, 0.0) * b_m)

                h_p99, n_cnt = _p99_reduce(best_h[core], vg, xp)
                b8_p99, _ = _p99_reduce(brk_b8_arr[core], vg, xp)
                out[0, rr] = _np(h_p99)
                out[1, rr] = _np(b8_p99)
                out[3, rr] = _np(n_cnt / 10000.0)

    cov = out[3]
    out[:, cov <= 0] = 0.0
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return {"r0": r0, "c0": c0, "data": out.astype(np.float16)}


def project_priority(url: str):
    proj = url.split("/Projects/")[1].split("/")[0] if "/Projects/" in url else url
    years = [int(y) for y in re.findall(r"(20\d{2})", proj)] or [
        2000 + int(y) for y in re.findall(r"(?:B|D)(\d{2})\b", proj.replace("_", " "))
    ]
    return (-(max(years) if years else 0), 0 if "QL1" in proj else 1, proj)


def _download_tile(url: str, dst: Path, tries: int = 4) -> Path:
    for i in range(tries):
        try:
            tmp = dst.with_suffix(".tif.part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)
            return dst
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))
    return dst


def build_scarp1m_3bands(urls: list[str], work_dir: Path, out_tif: Path, prefetch: int = 2) -> None:
    tiles_dir = work_dir / "tiles_1m"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    name_of = lambda u: u.rsplit("/", 1)[1][:-4]
    todo = [u for u in urls if not ((tiles_dir / f"{name_of(u)}.npz").exists() or (tiles_dir / f"{name_of(u)}.skip").exists())]

    with tempfile.TemporaryDirectory() as scratch:
        scratch_p = Path(scratch)
        ex = ThreadPoolExecutor(prefetch)
        futs = {}
        for i in range(min(prefetch, len(todo))):
            futs[i] = ex.submit(_download_tile, todo[i], scratch_p / f"{name_of(todo[i])}.tif")
        t_all = time.time()
        for i, u in enumerate(todo):
            if i + prefetch < len(todo):
                u_nxt = todo[i + prefetch]
                futs[i + prefetch] = ex.submit(_download_tile, u_nxt, scratch_p / f"{name_of(u_nxt)}.tif")
            nm = name_of(u)
            p_tif = futs.pop(i).result()
            try:
                res = process_tile_3bands(p_tif)
                if res is None:
                    (tiles_dir / f"{nm}.skip").write_text("outside grid\n", encoding="utf-8")
                else:
                    np.savez_compressed(tiles_dir / f"{nm}.npz", r0=res["r0"], c0=res["c0"], data=res["data"])
                if (i + 1) % 20 == 0 or i + 1 == len(todo):
                    print(f"  1m scarp tiles: {i + 1}/{len(todo)} ({(time.time() - t_all) / 60:.1f} min)", flush=True)
            finally:
                if p_tif.exists():
                    p_tif.unlink()
        ex.shutdown(wait=True)

    # Mosaic per-tile results with highest-coverage + newest/QL1 project priority
    order = sorted(urls, key=project_priority, reverse=True)
    best_cov = np.zeros((NR, NC), np.float32)
    stack = np.zeros((3, NR, NC), np.float32)
    for u in order:
        p_npz = tiles_dir / f"{name_of(u)}.npz"
        if not p_npz.exists():
            continue
        d = np.load(p_npz)
        r0, c0, a = int(d["r0"]), int(d["c0"]), d["data"].astype(np.float32)
        h, w = a.shape[1:]
        cov = a[3]
        cur = best_cov[r0:r0 + h, c0:c0 + w]
        take = (cov >= cur - 1e-3) & (cov > 0)
        for k in range(3):
            sub = stack[k, r0:r0 + h, c0:c0 + w]
            sub[take] = a[k][take]
        cur[take] = cov[take]

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(
        driver="GTiff", height=NR, width=NC, count=3, dtype="float32", crs=CRS,
        transform=Affine(RES, 0, GX0, 0, -RES, GY0), compress="deflate", predictor=3,
        tiled=True, blockxsize=256, blockysize=256,
    )
    tmp_out = out_tif.with_suffix(".tif.tmp")
    with rasterio.open(tmp_out, "w", **prof) as dst:
        for k, nm in enumerate(USED_3BANDS, 1):
            dst.write(stack[k - 1], k)
            dst.set_band_description(k, nm)
    shutil.move(str(tmp_out), str(out_tif))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default="./work/scarp1m")
    args = ap.parse_args()
    paths = DataPaths.from_root(args.data_dir)
    urls = extract_urls_from_tnm_items(paths.tnm_items_json)
    build_scarp1m_3bands(urls, Path(args.work_dir), paths.terrain_dir / "scarp1m_3bands_100m.tif")


if __name__ == "__main__":
    main()
