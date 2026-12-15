"""Thin (`all_touched=False`) 100 m EPSG:32611 vector rasterizers for NBMG and USGS DS-249 fault datasets."""
from __future__ import annotations

import os
import sqlite3
import struct
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.warp import transform as warp_transform


def rasterize_vector_lines_100m(lines_path: str | os.PathLike, known_tif: str | os.PathLike, where: str = "") -> np.ndarray:
    """Read vector lines (GeoJSON/Shapefile), reproject to contest CRS, rasterize thin, and mask outside/known."""
    with rasterio.open(known_tif) as s:
        k = s.read(1)
        tr, crs = s.transform, s.crs
    gdf = gpd.read_file(lines_path)
    if where:
        gdf = gdf.query(where)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(crs)
    shapes = [(geom, 1) for geom in gdf.geometry]
    arr = features.rasterize(shapes, out_shape=k.shape, transform=tr, fill=0, all_touched=False, dtype="uint8")
    valid, known = k >= 0, k == 1
    arr[~valid | known] = 0
    return arr > 0


def _parse_wkb_lines(buf: bytes, pos: int = 0) -> tuple[list[np.ndarray], int]:
    bo = "<" if buf[pos] == 1 else ">"
    (t,) = struct.unpack_from(bo + "I", buf, pos + 1)
    pos += 5
    has_z = bool(t & 0x80000000) or (1000 <= t % 100000 < 2000) or (3000 <= t % 100000 < 4000)
    has_m = bool(t & 0x40000000) or (2000 <= t % 100000 < 4000)
    base = (t & 0xFF) if t > 0xFFFF else t % 1000
    dim = 2 + int(has_z) + int(has_m)
    if base == 2:
        (n,) = struct.unpack_from(bo + "I", buf, pos)
        pos += 4
        a = np.frombuffer(buf, dtype=bo + "f8", count=n * dim, offset=pos).reshape(n, dim)[:, :2]
        return [a.copy()], pos + 8 * n * dim
    if base == 5:
        (k,) = struct.unpack_from(bo + "I", buf, pos)
        pos += 4
        out = []
        for _ in range(k):
            part, pos = _parse_wkb_lines(buf, pos)
            out += part
        return out, pos
    raise ValueError(f"Unsupported WKB geometry type: {t}")


def rasterize_ds249_gpkg_100m(gpkg_path: str | os.PathLike, known_tif: str | os.PathLike) -> np.ndarray:
    """Driver-independent SQLite/WKB GeoPackage reader & thin rasterizer for USGS DS-249 older bedrock faults."""
    uri = "file:" + Path(gpkg_path).resolve().as_posix() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        tab, col, srs = con.execute("SELECT table_name, column_name, srs_id FROM gpkg_geometry_columns").fetchone()
        org, code = con.execute(
            "SELECT organization, organization_coordsys_id FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs,)
        ).fetchone()
        lines = []
        for (blob,) in con.execute(f'SELECT "{col}" FROM "{tab}"'):
            if blob is None:
                continue
            assert blob[:2] == b"GP", "Invalid GeoPackage geometry header"
            off = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
            lines += _parse_wkb_lines(blob, off)[0]
    finally:
        con.close()

    src_crs = f"{org}:{code}"
    with rasterio.open(known_tif) as s:
        k = s.read(1)
        tr, crs = s.transform, s.crs
    if str(crs).upper() != src_crs.upper():
        lines = [
            np.column_stack(warp_transform(src_crs, crs, ln[:, 0].tolist(), ln[:, 1].tolist()))
            for ln in lines
        ]
    shapes = [({"type": "LineString", "coordinates": ln.tolist()}, 1) for ln in lines if len(ln) >= 2]
    arr = features.rasterize(shapes, out_shape=k.shape, transform=tr, fill=0, all_touched=False, dtype="uint8")
    arr[(k < 0) | (k == 1)] = 0
    return arr > 0
