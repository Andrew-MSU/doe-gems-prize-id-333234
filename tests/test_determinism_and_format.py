"""Unit and end-to-end verification tests for the DOE GEMS Prize reproducibility package."""
from __future__ import annotations

import numpy as np

from gems_repro import TARGET_PIXELS, TARGET_SHA256
from gems_repro.assembly.despur import prune_perp_spurs
from gems_repro.config import DataPaths
from gems_repro.proposals.strand_pool import centre_line, dash_every, dash_tier_map


def test_no_hardcoded_machine_paths_in_package():
    """Ensure zero machine-specific `G:/`, `D:/`, or `C:/Users` paths exist anywhere in the public repository."""
    from pathlib import Path
    repo = Path(__file__).resolve().parent.parent
    forbidden = ("G:/My Drive", "G:\\My Drive", "D:/gems_", "D:\\gems_", "C:/Users/", "C:\\Users\\")
    targets = [p for p in repo.rglob("*.py") if "test_determinism_and_format.py" not in p.name]
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Found hardcoded path {bad!r} in {p}"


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


def test_reproduced_output_matches_id333234_if_present():
    from pathlib import Path
    from gems_repro.assembly.verify import verify_submission_geotiff

    repo = Path(__file__).resolve().parent.parent
    out_tif = repo / "outputs" / "submission_id333234_newonly.tif"
    paths = DataPaths.from_root()
    if out_tif.exists() and paths.existing_faults_tif.exists():
        res = verify_submission_geotiff(out_tif, paths.existing_faults_tif, expect_exact_id333234=True)
        assert res["pixels"] == TARGET_PIXELS
        assert res["sha256"] == TARGET_SHA256
