"""Unit and end-to-end verification tests for the DOE GEMS Prize reproducibility package."""
from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

from gems_repro import TARGET_PIXEL_SHA256, TARGET_PIXELS, TARGET_SHA256
from gems_repro.assembly.despur import prune_perp_spurs
from gems_repro.config import DataPaths
from gems_repro.io_utils import _integers, _tiff_entries, canonicalize_geotiff_deflate, sha256_file, write_newonly
from gems_repro.proposals.strand_pool import dash_every, dash_tier_map

# Absolute paths that only exist on a particular computer. Relative data-dir
# paths and URL schemes (https://) are fine. The drive-letter pattern requires
# the letter not to continue an identifier, so it does not match the "s:" in "https://".
_MACHINE_PATH = re.compile(r"/workspace(?:/|$)|/home/|/Users/|(?<![A-Za-z])[A-Za-z]:[\\/]")
_SKIP_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    "site-packages",
    "data",
    "outputs",
    ".pytest_cache",
}


def machine_specific_path_hits(text: str) -> list[str]:
    return [m.group(0) for m in _MACHINE_PATH.finditer(text)]


def test_machine_path_detector_flags_absolute_paths():
    assert machine_specific_path_hits("p = '/workspace/candidates/a.tif'")
    assert machine_specific_path_hits("p = '/home/ubuntu/proj'")
    assert machine_specific_path_hits("p = '/Users/me/proj'")
    assert machine_specific_path_hits("p = 'D:/gems_lidarseg/ens'")
    assert machine_specific_path_hits("p = 'C:/Users/a/file.tif'")
    assert machine_specific_path_hits("p = 'C:\\\\Users\\\\a\\\\file.tif'")
    assert machine_specific_path_hits("EPSG:32611, https://gdr.openei.org/files, data/proposals_and_labels") == []


def test_no_hardcoded_machine_paths_in_package():
    """Source files resolve data through `--data-dir` and contain no absolute machine paths."""
    repo = Path(__file__).resolve().parent.parent
    for p in repo.rglob("*.py"):
        if p.name == "test_determinism_and_format.py":
            continue
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in p.parts):
            continue
        hits = machine_specific_path_hits(p.read_text(encoding="utf-8"))
        assert not hits, f"Found machine-specific path {hits!r} in {p}"


def test_despur_preserves_trunks_and_dashes():
    """Verify perpendicular T-junction spurs are removed without breaking main fault trunks or 1-in-3 dashes."""
    m = np.zeros((30, 30), dtype=bool)
    # Main horizontal fault trunk (20 px)
    m[15, 5:25] = True
    # Perpendicular canyon spur branching off interior of trunk ((14,14) is 8-connected collar to (15,13..15))
    m[11:15, 14] = True
    # 1-in-3 dash line nearby
    m[5, [6, 9, 12, 15]] = True

    cleaned, info = prune_perp_spurs(m, np.zeros_like(m))
    assert info["spurs_removed"] == 1 and info["spur_px_removed"] == 3
    assert cleaned[15, 5:25].all(), "Main fault trunk must remain 100% intact"
    assert not cleaned[11:14, 14].any(), "Perpendicular spur tip pixels must be removed"
    assert cleaned[5, [6, 9, 12, 15]].all(), "1-in-3 dashes must never be touched"


def test_dash_operators_deterministic():
    m = np.zeros((20, 20), dtype=bool)
    m[10, 2:14] = True
    d1 = dash_tier_map(m, 3)
    d2 = dash_every(m, 3)
    assert np.array_equal(d1, d2)
    assert int(d1.sum()) == 4


def _tiff_compression(path: Path) -> int:
    data = bytearray(path.read_bytes())
    endian, entries = _tiff_entries(data)
    by_tag = {e[0]: e for e in entries}
    return _integers(data, endian, by_tag[259])[0]


def _assert_strips_are_zlib_level6(path: Path) -> None:
    data = bytearray(path.read_bytes())
    endian, entries = _tiff_entries(data)
    by_tag = {e[0]: e for e in entries}
    offsets = _integers(data, endian, by_tag[273])
    counts = _integers(data, endian, by_tag[279])
    assert offsets, "expected striped DEFLATE output"
    for off, cnt in zip(offsets, counts):
        stored = bytes(data[off:off + cnt])
        assert zlib.compress(zlib.decompress(stored), 6) == stored


def test_write_newonly_normalizes_deflate_to_zlib_level6(tmp_path):
    """File bytes stay on zlib level 6 even when GDAL compresses with libdeflate."""
    import rasterio
    from rasterio.transform import from_origin

    h, w = 16, 48
    mask = np.zeros((h, w), dtype=bool)
    mask[3, 4:20] = True
    mask[8, 10:12] = True
    prof = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": w,
        "height": h,
        "count": 1,
        "crs": "EPSG:32611",
        "transform": from_origin(300000.0, 4500000.0, 100.0, 100.0),
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": False,
        "blockysize": 2,
    }
    raw = tmp_path / "raw.tif"
    with rasterio.open(raw, "w", **prof) as dst:
        dst.write(mask.astype("float32"), 1)
    canonicalize_geotiff_deflate(raw)
    _assert_strips_are_zlib_level6(raw)
    with rasterio.open(raw) as src:
        assert np.array_equal(src.read(1), mask.astype("float32"))
        assert src.crs.to_epsg() == 32611
        assert src.nodata is not None and np.isnan(src.nodata)
        assert _tiff_compression(raw) in {8, 32946}
    again = raw.read_bytes()
    canonicalize_geotiff_deflate(raw)
    assert raw.read_bytes() == again

    out = tmp_path / "submission.tif"
    digest = write_newonly(out, mask, prof)
    _assert_strips_are_zlib_level6(out)
    assert sha256_file(out) == digest
    assert write_newonly(out, mask, prof) == digest


def test_reproduced_output_matches_id333234_if_present():
    repo = Path(__file__).resolve().parent.parent
    out_tif = repo / "outputs" / "submission_id333234_newonly.tif"
    paths = DataPaths.from_root()
    if out_tif.exists() and paths.existing_faults_tif.exists():
        from gems_repro.assembly.verify import verify_submission_geotiff

        res = verify_submission_geotiff(out_tif, paths.existing_faults_tif, expect_exact_id333234=True)
        assert res["pixels"] == TARGET_PIXELS
        assert res["pixel_sha256"] == TARGET_PIXEL_SHA256
        assert res["sha256"] == TARGET_SHA256
