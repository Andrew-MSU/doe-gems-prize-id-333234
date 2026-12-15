#!/usr/bin/env python3
"""Write the pool strands outside v9.7a whose per-strand score lies in a band, as a part raster.

A part raster is an input for build_probe.py (add mode) and build_tier_map.py, not an upload.
Since the tiered map (id-330164) measured what dashes keep, a line set pays as one-in-three dashes
from a hit rate of about 3%, where a solid line needs 6%. The pool outside v9.7a was set aside on
the solid figure. This script cuts it into score bands so each band can be scored as dashes.

  python scripts/lb/build_pool_part.py --lo 0.05 --only-source p5_loose --only-source p5v2 --out data/probes/part_pool_p5_family_ge_005.tif
  python scripts/lb/build_pool_part.py --lo 0.05 --hi 0.08 --out data/probes/part_pool_p_hit_005_008.tif
      [--scores data/snap/hand_like_calibrated.csv] [--col p_hit] [--skip-source humanstyle_v1]

Strands of source v97a are never taken. --only-source takes the named sources only, --skip-source
leaves sources out (both repeatable). The score's error depends on the source (hand_like_check.py:
it doubles the measured rate of the chain pool and of the humanstyle dense extras, and is right on
the loose P5 tier), so a part is best cut from one source family.
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import rasterio

KNOWN = "./data/01-raw-drivendata/existing_faults.tif"
POOL = "data/snap/pool_strands.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lo", type=float, required=True, help="lowest score taken")
    ap.add_argument("--hi", type=float, default=2.0, help="scores below this are taken")
    ap.add_argument("--scores", default="data/snap/hand_like_calibrated.csv")
    ap.add_argument("--col", default="p_hit")
    ap.add_argument("--skip-source", action="append", default=[])
    ap.add_argument("--only-source", action="append", default=[], help="take only these sources (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with rasterio.open(KNOWN) as d:
        ef = d.read(1); prof = d.profile.copy()
    scored = (ef >= 0) & (ef != 1)
    sc = pd.read_csv(a.scores).set_index("id")[a.col]
    skip = {"v97a", *a.skip_source}
    strands = [s for s in json.load(open(POOL))["strands"]
               if s["source"] not in skip and (not a.only_source or s["source"] in a.only_source)]
    missing = [s["id"] for s in strands if s["id"] not in sc.index]
    assert not missing, f"{len(missing)} pool strands have no score"
    take = [s for s in strands if a.lo <= float(sc[s["id"]]) < a.hi]
    out = np.zeros(ef.shape, bool)
    by = {}
    for s in take:
        out[s["rows"], s["cols"]] = True
        b = by.setdefault(s["source"], [0, 0, 0.0])
        b[0] += 1; b[1] += len(s["rows"]); b[2] += float(sc[s["id"]]) * len(s["rows"])
    out &= scored
    n = sum(len(s["rows"]) for s in take)
    exp = sum(float(sc[s["id"]]) * len(s["rows"]) for s in take)
    p = prof.copy(); p.update(driver="GTiff", count=1, dtype="float32", nodata=float("nan"), compress="deflate")
    with rasterio.open(a.out, "w", **p) as d:
        d.write(out.astype("float32"), 1)
    rec = {"recipe": {"scores": a.scores, "col": a.col, "lo": a.lo, "hi": a.hi, "skipped_sources": sorted(skip),
                      "only_sources": sorted(a.only_source)},
           "strands": len(take), "px": int(out.sum()), "px_listed": int(n),
           "mean_score": round(exp / max(n, 1), 4), "expected_hits_if_the_score_held": round(exp, 1),
           "by_source": {k: {"strands": v[0], "px": v[1], "mean_score": round(v[2] / v[1], 4)} for k, v in sorted(by.items())},
           "sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest()}
    json.dump(rec, open(a.out + ".json", "w"), indent=1)
    print(f"{a.col} in [{a.lo}, {a.hi}): {len(take)} strands, {int(out.sum()):,} px; mean {a.col} {exp / max(n, 1):.3f}; "
          f"{exp:.0f} hits if the score held")
    for k, v in sorted(by.items()):
        print(f"   {k:18s} {v[0]:5d} strands {v[1]:7,d} px  mean {v[2] / v[1]:.3f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
