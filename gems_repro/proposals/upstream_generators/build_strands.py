#!/usr/bin/env python3
"""Build the table of candidate strands for expert review.

A strand is one 8-connected group of predicted pixels. Each gets an id that
depends only on its pixels, so review labels survive rebuilds and renumbering
(the old chip reviewer renumbered strands every build, which is how one round
of review became unusable).

Candidates:
  base   every strand of the base map (the current best)
  extra  strands of other maps that the base map does not cover, farther than
         --dead-zone px from a known fault

  python scripts/review/build_strands.py --known K --base BASE.tif \
      --extra humanstyle_v1=PATH.tif --out data/review/strands.json
"""
import argparse
import hashlib
import json
import os

import numpy as np
import rasterio
from scipy import ndimage as ndi


def strand_id(rows, cols):
    order = np.lexsort((cols, rows))
    buf = np.column_stack([rows[order], cols[order]]).astype("<i4").tobytes()
    return hashlib.sha1(buf).hexdigest()[:10]


def read_mask(path):
    with rasterio.open(path) as s:
        return np.nan_to_num(s.read(1).astype("float32")) > 0


def strands_of(mask, source, tr, dk, min_px):
    lab, n = ndi.label(mask, np.ones((3, 3)))
    out = []
    for sid, sl in enumerate(ndi.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == sid)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        if rr.size < min_px:
            continue
        x = tr.c + (cc + 0.5) * tr.a
        y = tr.f + (rr + 0.5) * tr.e
        out.append({
            "id": strand_id(rr, cc), "source": source, "n_px": int(rr.size),
            "rows": rr.tolist(), "cols": cc.tolist(),
            "x": float(x.mean()), "y": float(y.mean()),
            "xmin": float(x.min()), "xmax": float(x.max()), "ymin": float(y.min()), "ymax": float(y.max()),
            "dist_known_min_px": round(float(dk[rr, cc].min()), 1),
            "dist_known_mean_px": round(float(dk[rr, cc].mean()), 1),
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--known", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--base-name", default="base")
    ap.add_argument("--extra", action="append", default=[], help="name=path of another map to mine for uncovered strands")
    ap.add_argument("--min-gap", type=float, default=3.0, help="extra pixels must be farther than this from the base map")
    ap.add_argument("--dead-zone", type=float, default=4.5)
    ap.add_argument("--min-px", type=int, default=5, help="drop extra strands shorter than this")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    with rasterio.open(a.known) as s:
        k = s.read(1)
        tr = s.transform
    known, valid = k == 1, k >= 0
    scored = valid & ~known
    dk = ndi.distance_transform_edt(~known)

    base = read_mask(a.base) & scored
    strands = strands_of(base, a.base_name, tr, dk, 1)
    covered = base.copy()
    for spec in a.extra:
        name, path = spec.split("=", 1)
        m = read_mask(path) & scored
        keep = m & (dk > a.dead_zone) & (ndi.distance_transform_edt(~covered) > a.min_gap)
        new = strands_of(keep, name, tr, dk, a.min_px)
        strands += new
        for st in new:
            covered[st["rows"], st["cols"]] = True
        print(f"{name}: {int(m.sum()):,} px, {int(keep.sum()):,} uncovered, {len(new)} strands of {a.min_px}+ px "
              f"({sum(s['n_px'] for s in new):,} px)")

    ids = [s["id"] for s in strands]
    assert len(ids) == len(set(ids)), "strand ids collide"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {"grid": {"rows": int(k.shape[0]), "cols": int(k.shape[1]), "x0": tr.c, "y0": tr.f, "px_m": tr.a, "crs": "EPSG:32611"},
            "base": os.path.basename(a.base), "extra": a.extra, "min_gap_px": a.min_gap, "dead_zone_px": a.dead_zone}
    json.dump({"meta": meta, "strands": strands}, open(a.out, "w"))
    by = {}
    for s in strands:
        by.setdefault(s["source"], [0, 0])
        by[s["source"]][0] += 1
        by[s["source"]][1] += s["n_px"]
    print(f"{len(strands)} strands -> {a.out}")
    for name, (n, px) in by.items():
        print(f"  {name}: {n} strands, {px:,} px")


if __name__ == "__main__":
    main()
