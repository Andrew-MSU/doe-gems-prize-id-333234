"""GeoTIFF I/O, checksum, and DrivenData competition format utilities."""
from __future__ import annotations

import hashlib
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import rasterio

GRID_H = 3730
GRID_W = 3292
GRID_EPSG = 32611
G_HIDDEN_EQUIV = 12108.0

# TIFF compression codes whose strip/tile payloads are zlib wrappers (RFC 1950).
_DEFLATE_CODES = {8, 32946}
_STRIP_OFFSETS, _STRIP_COUNTS = 273, 279
_TILE_OFFSETS, _TILE_COUNTS = 324, 325
_ZLIB_LEVEL = 6


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_pixels(arr: np.ndarray) -> str:
    """SHA-256 of a row-major little-endian float32 pixel array.

    This digest covers the map values only, so it does not change when a DEFLATE
    implementation rewrites the GeoTIFF container.
    """
    a = np.ascontiguousarray(arr, dtype="<f4")
    return hashlib.sha256(a.tobytes()).hexdigest()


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
    """Write a DrivenData-compliant float32 `{0.0, 1.0}` deflate GeoTIFF with `NaN` nodata tag.

    Strips or tiles are then recompressed with zlib level 6. GDAL builds that link
    libdeflate (the rasterio 1.5 / GDAL 3.12 wheels) emit different DEFLATE bytes
    than zlib at the same level. The published `id-333234` file uses zlib level 6,
    and this rewrite keeps that file hash without pinning rasterio or GDAL.
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    prof = ref_profile.copy()
    prof.update(driver="GTiff", count=1, dtype="float32", nodata=float("nan"), compress="deflate")
    with rasterio.open(out_p, "w", **prof) as dst:
        dst.write(np.asarray(mask, dtype=bool).astype("float32"), 1)
    canonicalize_geotiff_deflate(out_p)
    return sha256_file(out_p)


def canonicalize_geotiff_deflate(path: str | os.PathLike) -> None:
    """Recompress classic-TIFF DEFLATE strips or tiles with zlib level 6, in place.

    Pixels, tag order, and GeoTIFF keys are left as GDAL wrote them. Only the
    compressed payloads and the offset/byte-count arrays change, and only when
    a payload is not already a zlib level-6 stream of the same bytes.
    """
    path = Path(path)
    data = bytearray(path.read_bytes())
    endian, entries = _tiff_entries(data)
    by_tag = {tag: entry for tag, entry in ((e[0], e) for e in entries)}
    comp = _integers(data, endian, by_tag[259])[0]
    if comp not in _DEFLATE_CODES:
        raise ValueError(f"{path} compression tag {comp} is not DEFLATE")

    if _STRIP_OFFSETS in by_tag:
        off_entry, cnt_entry = by_tag[_STRIP_OFFSETS], by_tag[_STRIP_COUNTS]
    elif _TILE_OFFSETS in by_tag:
        off_entry, cnt_entry = by_tag[_TILE_OFFSETS], by_tag[_TILE_COUNTS]
    else:
        raise ValueError(f"{path} has no strip or tile offsets")

    offsets = _integers(data, endian, off_entry)
    counts = _integers(data, endian, cnt_entry)
    if len(offsets) != len(counts) or not offsets:
        raise ValueError(f"{path} has mismatched strip offsets and byte counts")
    for entry in (off_entry, cnt_entry):
        table_at = _external_value_offset(data, endian, entry)
        if table_at is not None and table_at >= offsets[0]:
            raise ValueError(f"{path} stores a DEFLATE offset table after the image data")

    payloads: list[bytes] = []
    changed = False
    for off, cnt in zip(offsets, counts):
        old = bytes(data[off:off + cnt])
        new = zlib.compress(zlib.decompress(old), _ZLIB_LEVEL)
        payloads.append(new)
        changed = changed or new != old
    if not changed:
        return

    cursor = offsets[0]
    for off, cnt in zip(offsets, counts):
        if off != cursor:
            raise ValueError(f"{path} DEFLATE blocks are not a contiguous run")
        cursor += cnt
    if cursor != len(data):
        raise ValueError(f"{path} has {len(data) - cursor} trailing bytes after the DEFLATE blocks")

    out = bytearray(data[:offsets[0]])
    new_offsets: list[int] = []
    pos = offsets[0]
    for payload in payloads:
        new_offsets.append(pos)
        out += payload
        pos += len(payload)
    _write_integers(out, endian, off_entry, new_offsets)
    _write_integers(out, endian, cnt_entry, [len(p) for p in payloads])
    path.write_bytes(out)


def _tiff_entries(data: bytearray) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Return endian and `(tag, type, count, value_field_pos)` for the first IFD."""
    if data[:2] == b"II":
        endian = "<"
    elif data[:2] == b"MM":
        endian = ">"
    else:
        raise ValueError("not a TIFF")
    magic = struct.unpack_from(endian + "H", data, 2)[0]
    if magic != 42:
        raise ValueError(f"only classic TIFF is rewritten (magic {magic})")
    ifd = struct.unpack_from(endian + "I", data, 4)[0]
    n = struct.unpack_from(endian + "H", data, ifd)[0]
    entries = []
    for i in range(n):
        pos = ifd + 2 + 12 * i
        tag, typ, count = struct.unpack_from(endian + "HHI", data, pos)
        entries.append((tag, typ, count, pos + 8))
    return endian, entries


def _external_value_offset(data: bytearray, endian: str, entry: tuple[int, int, int, int]) -> int | None:
    _tag, typ, count, field = entry
    width = 2 if typ == 3 else 4
    if width * count <= 4:
        return None
    return struct.unpack_from(endian + "I", data, field)[0]


def _integers(data: bytearray, endian: str, entry: tuple[int, int, int, int]) -> list[int]:
    _tag, typ, count, field = entry
    if typ not in (3, 4):
        raise ValueError(f"TIFF tag {_tag} has unsupported type {typ}")
    width = 2 if typ == 3 else 4
    char = "H" if typ == 3 else "I"
    nbytes = width * count
    if nbytes <= 4:
        buf = bytes(data[field:field + nbytes])
    else:
        off = struct.unpack_from(endian + "I", data, field)[0]
        buf = bytes(data[off:off + nbytes])
    return list(struct.unpack(endian + char * count, buf))


def _write_integers(buf: bytearray, endian: str, entry: tuple[int, int, int, int], values: list[int]) -> None:
    _tag, typ, count, field = entry
    if len(values) != count:
        raise ValueError(f"TIFF tag {_tag} expected {count} values, got {len(values)}")
    fmt_char = "H" if typ == 3 else "I"
    packed = struct.pack(endian + fmt_char * count, *values)
    if len(packed) <= 4:
        buf[field:field + len(packed)] = packed
        return
    off = struct.unpack_from(endian + "I", buf, field)[0]
    if off + len(packed) > len(buf):
        raise ValueError(f"TIFF tag {_tag} value array is not inside the header prefix")
    buf[off:off + len(packed)] = packed
