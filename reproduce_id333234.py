#!/usr/bin/env python3
"""One-command deterministic reproduction of DOE GEMS Prize Selected Submission `id-333234`.

Target output invariants:
  - Grid      : 3730 x 3292, 100 m, EPSG:32611, float32 in {0.0, 1.0}, NaN nodata, deflate (zlib level 6)
  - Pixels    : 22,321
  - Pixel SHA : 04bc32d52c2c3af7208fcadd4f9afccf83469e785eb67144be9371505b121320
  - File SHA  : 2eb5c9fc58c62c4d9acfe7219007cd8bc2edcdc05f75f8e1ebe6b39a2d42a5a0

Usage:
  python reproduce_id333234.py --data-dir ./data --out ./outputs/submission_id333234_newonly.tif
  python reproduce_id333234.py --data-dir ./data --out ./outputs/submission_id333234_newonly.tif --verify-determinism
"""
from __future__ import annotations

import os

os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import sys
from pathlib import Path

from gems_repro import TARGET_PIXELS, TARGET_SHA256, TARGET_SUBMISSION_ID
from gems_repro.assembly.build_id333234 import run_full_pipeline_id333234
from gems_repro.config import DataPaths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="Root data directory (default: ./data or $GEMS_DATA_DIR)")
    ap.add_argument("--out", default="./outputs/submission_id333234_newonly.tif", help="Output GeoTIFF path")
    ap.add_argument("--verify-determinism", action="store_true", help="Run two independent passes and assert identical SHA-256 bytes")
    args = ap.parse_args()

    paths = DataPaths.from_root(args.data_dir)
    out_p = Path(args.out).resolve()

    print(f"=== Reproducing DOE GEMS Prize Submission {TARGET_SUBMISSION_ID} ===")
    print(f"Data directory : {paths.root}")
    print(f"Output GeoTIFF : {out_p}")

    res1 = run_full_pipeline_id333234(paths, out_p, expect_exact_sha=True)
    (out_p.with_suffix(out_p.suffix + ".json")).write_text(json.dumps(res1, indent=2), encoding="utf-8")
    print(json.dumps(res1, indent=2))

    if args.verify_determinism:
        out_p2 = out_p.with_name(out_p.stem + "_pass2.tif")
        print("\n=== Running second independent pass to verify byte-for-byte determinism ===")
        res2 = run_full_pipeline_id333234(paths, out_p2, expect_exact_sha=True)
        assert res1["sha256"] == res2["sha256"] == TARGET_SHA256, f"Determinism mismatch: {res1['sha256']} vs {res2['sha256']}"
        assert res1["pixels"] == res2["pixels"] == TARGET_PIXELS
        out_p2.unlink(missing_ok=True)
        print(f"DETERMINISM VERIFIED: Pass 1 == Pass 2 == {TARGET_SHA256} ({TARGET_PIXELS:,} px)")


if __name__ == "__main__":
    sys.exit(main())
