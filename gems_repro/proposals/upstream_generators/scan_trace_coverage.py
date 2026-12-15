#!/usr/bin/env python3
"""Which strands of the base map do the November scan traces cover?

Andrew scanned the whole map on Nov 11 and 12 and traced every fault structure he saw (902 lines,
data/labels/scan_trace_andrew_laskowski_2026-11-120420.json; raster by confidence beside it). Until
Nov 18 those traces were scored only as new lines away from the map (4.8% and 3.7%). This script
writes, strand by strand, the share of the strand's pixels that lie within --within px of a trace,
so that "a strand he traced" can be scored as a group, the way the October traces were.

  python scripts/lb/scan_trace_coverage.py --out data/snap/strand_scan_trace_coverage.csv
      [--traces data/labels/scan_trace_andrew_laskowski_2026-11-120420_conf_100m.tif]
      [--strands data/review/strands.json] [--tiers data/snap/v97a_tiers.csv] [--within 3]

Columns: id, n_px, tier, cov_nov (any confidence), cov_nov23 (confidence 2 or 3), cov_nov_1px (within
1.5 px, any confidence). A strand counts as traced when cov_nov is at least 0.5. Feed the table to
build_minus_strands.py with a query, for example "cov_nov < 0.5" to keep the traced strands only.
"""
import argparse
import csv
import json

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default="data/labels/scan_trace_andrew_laskowski_2026-11-120420_conf_100m.tif")
    ap.add_argument("--strands", default="data/review/strands.json")
    ap.add_argument("--tiers", default="data/snap/v97a_tiers.csv")
    ap.add_argument("--base-name", default="v97a")
    ap.add_argument("--within", type=float, default=3.0, help="px distance from a trace that counts as covered")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    conf = rasterio.open(a.traces).read(1)
    d_any = ndi.distance_transform_edt(conf == 0)
    d_23 = ndi.distance_transform_edt(conf < 2)
    tiers = {r["id"]: r["grp"] for r in csv.DictReader(open(a.tiers))}
    rows = []
    for s in json.load(open(a.strands))["strands"]:
        if s["source"] != a.base_name:
            continue
        r, c = np.asarray(s["rows"]), np.asarray(s["cols"])
        rows.append({"id": s["id"], "n_px": len(r), "tier": tiers.get(s["id"], ""),
                     "cov_nov": round(float(np.mean(d_any[r, c] <= a.within)), 4),
                     "cov_nov23": round(float(np.mean(d_23[r, c] <= a.within)), 4),
                     "cov_nov_1px": round(float(np.mean(d_any[r, c] <= 1.5)), 4)})
    T = pd.DataFrame(rows)
    T.to_csv(a.out, index=False)
    n = T.n_px
    print(f"{len(T)} strands, {int(n.sum()):,} px; trace pixels {int((conf > 0).sum()):,} ({int((conf >= 2).sum()):,} of confidence 2 or 3)")
    for name, m in (("traced (cov_nov >= 0.5)", T.cov_nov >= 0.5), ("traced, confidence 2 or 3 (cov_nov23 >= 0.5)", T.cov_nov23 >= 0.5)):
        print(f"  {name}: {int(m.sum())} strands, {int(n[m].sum()):,} px; "
              + ", ".join(f"{t} tier {int(n[m & (T.tier == t)].sum()):,} of {int(n[T.tier == t].sum()):,} px" for t in ("agree", "other")))
    print("->", a.out)


if __name__ == "__main__":
    main()
