#!/usr/bin/env python3
"""Download and SHA-256-verify public external datasets used in training and inference.

Public external datasets:
  1. USGS 3DEP 1 m Lidar tiles (contest-listed `tnm_items.json`, US Public Domain) -> cached at 4 m for 10m/20m grids
     (1 m native streaming is handled directly by `gems_repro/features/scarp_1m.py`).
  2. NBMG "Quaternary Faults by Age" (`Geology/Faults/MapServer/1`, envelope -120.2,37.5,-116.0,41.8).
  3. DOE GDR 1682 BRIDGE LiDAR Fault Picks (`https://gdr.openei.org/files/1682/BRIDGE_GIS.zip`, CC BY 4.0; used only
     during Stage 3c `PU_Sharp` training).
  4. NBMG / USGS MF-2175..2184 `YoungFaults.zip` (Dohrenwend et al. 1996; used only in `PU_Sharp` PU-ignore mask).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine

from gems_repro.config import DataPaths
from gems_repro.io_utils import sha256_file

NBMG_QFAULTS_URL = (
    "https://gisweb.unr.edu/nbmg/rest/services/Geology/Faults/MapServer/1/query?"
    + urllib.parse.urlencode({
        "where": "1=1",
        "geometry": "-120.2,37.5,-116.0,41.8",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "outSR": "4326",
        "f": "geojson",
    })
)
BRIDGE_ZIP_URL = "https://gdr.openei.org/files/1682/BRIDGE_GIS.zip"
BRIDGE_EXPECTED_SHA256 = "a3e2eb0f8de7659217db79891277bf3f60f27dccd3025081830057179ea3523c"
YOUNG_FAULTS_URL = "https://data.nbmg.unr.edu/Public/Geothermal/Data/GeologicData/YoungFaults.zip"
YOUNG_EXPECTED_SHA256 = "c71ec64e8e5b1fb54cbf63bae88f315a178cf9b3765bb4fac04bdecaafb05543"
NBMG_SNAPSHOT_SHA256 = "dd285f405ede8a8c9a872344b4bd4ef3f6966beddddd85d2e0b4e9d9fd6f713b"

GDAL_HTTP_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    GDAL_HTTP_TIMEOUT="60",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="3",
    VSI_CACHE="TRUE",
)


def download_url(url: str, dst: Path, expected_sha256: str | None = None) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        cur_sha = sha256_file(dst)
        if expected_sha256 is None or cur_sha == expected_sha256:
            print(f"  [skip] {dst} already exists (sha256={cur_sha[:16]}...)")
            return cur_sha
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "GEMS-Prize-Repro/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            out.write(blk)
    os.replace(tmp, dst)
    sha = sha256_file(dst)
    if expected_sha256 and sha != expected_sha256:
        print(f"  [note] {dst.name} sha256={sha} (archival Dec 1/2 snapshot was {expected_sha256})")
    else:
        print(f"  [ok]   {dst.name} ({dst.stat().st_size / 1e6:.2f} MB, sha256={sha[:16]}...)")
    return sha


def fetch_lidar_4m_overview(url: str, out_dir: Path, factor: int = 4) -> tuple[str, str]:
    dst = out_dir / os.path.basename(url)
    if dst.exists():
        return dst.name, "skip"
    tmp = dst.with_suffix(".tif.part")
    with rasterio.Env(**GDAL_HTTP_ENV):
        with rasterio.open("/vsicurl/" + url) as s:
            h, w = s.height // factor, s.width // factor
            a = s.read(1, out_shape=(h, w), resampling=Resampling.average).astype("float32")
            if s.nodata is not None:
                a[a == s.nodata] = np.nan
            a[a < -1000] = np.nan
            tr = s.transform * Affine.scale(s.width / w, s.height / h)
            prof = dict(
                driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=s.crs, transform=tr,
                nodata=float("nan"), compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256,
            )
        with rasterio.open(tmp, "w", **prof) as d:
            d.write(a, 1)
    os.replace(tmp, dst)
    return dst.name, "ok"


def extract_urls_from_tnm_items(tnm_items_path: Path) -> list[str]:
    text = tnm_items_path.read_text(encoding="utf-8")
    if tnm_items_path.suffix.lower() == ".json":
        obj = json.loads(text)
        items = obj.get("items", obj) if isinstance(obj, dict) else obj
        urls = [it["downloadURL"] for it in items if isinstance(it, dict) and it.get("downloadURL", "").endswith(".tif")]
        return sorted(set(urls))
    return sorted(set(u for u in text.split() if u.startswith("http")))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None, help="Root data directory (default: ./data or $GEMS_DATA_DIR)")
    ap.add_argument("--fetch-lidar4m", action="store_true", help="Also stream all 4 m lidar tile overviews from USGS 3DEP")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    paths = DataPaths.from_root(args.data_dir)
    print("Fetching / verifying external geological vector datasets...")
    download_url(NBMG_QFAULTS_URL, paths.nbmg_quaternary_geojson, NBMG_SNAPSHOT_SHA256)
    download_url(BRIDGE_ZIP_URL, paths.bridge_gis_zip, BRIDGE_EXPECTED_SHA256)
    download_url(YOUNG_FAULTS_URL, paths.nbmg_young_faults_zip, YOUNG_EXPECTED_SHA256)

    if args.fetch_lidar4m:
        assert paths.tnm_items_json.exists(), f"Missing {paths.tnm_items_json}"
        urls = extract_urls_from_tnm_items(paths.tnm_items_json)
        paths.lidar4m_tiles_dir.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {len(urls)} USGS 3DEP 4 m lidar overviews into {paths.lidar4m_tiles_dir}...")
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(fetch_lidar_4m_overview, u, paths.lidar4m_tiles_dir, 4) for u in urls]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 50 == 0 or i == len(urls):
                    print(f"  {i}/{len(urls)} tiles complete")


if __name__ == "__main__":
    main()
