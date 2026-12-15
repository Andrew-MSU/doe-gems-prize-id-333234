#!/usr/bin/env python3
"""Turn the review round, the known faults and the candidate pools into training labels for the
lidar scarp model. Runs on this machine; the output folder is all Colab needs besides the lidar.

Line kinds written to labels.json (all coordinates EPSG:32611):
  precise     a line the reviewer drew on lidar (a redraw of a candidate, or an extra fault)
  online      a candidate answered "fault": a scarp lies within about 60 m of it, exact place unknown
  moved_from  a candidate answered "fault, line is off" and redrawn: the candidate is not on the fault
  reject      a candidate answered "not a fault"
  unsure      a candidate answered "can't tell" (kept for evaluation, never used as a label)
  known       centre line of a mapped fault (1:250k, so the scarp is somewhere within about 250 m)

Ground the reviewer left undrawn is unknown, not negative. Background negatives are taken only from
ground no generator and no person ever proposed a fault on (mask100.npz, `excl`).

  python scripts/scarpnet/make_labels.py --strands data/review/strands.json --labels data/review/round1/labels.csv \
      --lines data/review/round1/drawn_lines.json --known K --pool data/snap/pool_strands.json \
      --groups data/snap/lines_groups.json --cov data/snap/lidar_cov_100m.npy --out data/scarpnet/labels [--skip-extras-near ids]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "snap"))
from geo import fold_of  # noqa: E402
from strip_features import strand_line  # noqa: E402

WINDOW_M = 3072.0


def length(xy):
    xy = np.asarray(xy, float)
    return float(np.hypot(*np.diff(xy, axis=0).T).sum())


def point_at(xy, t):
    xy = np.asarray(xy, float)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    return np.array([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strands", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--known", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--cov", required=True, help="100 m lidar coverage mask (.npy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-extras-near", default="6c0edcc818", help="extra lines near these strands are left out (doubtful)")
    ap.add_argument("--n-known", type=int, default=1200)
    ap.add_argument("--n-background", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261110)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    tab = json.load(open(a.strands))
    grid = tab["meta"]["grid"]
    by = {s["id"]: s for s in tab["strands"]}
    lab = pd.read_csv(a.labels).set_index("id")
    drawn = json.load(open(a.lines))
    redrawn = {r["strand"]: r["line"] for r in drawn["redrawn"] if len(r["line"]) >= 2 and length(r["line"]) >= 80}
    skip_near = set(filter(None, a.skip_extras_near.split(",")))
    with rasterio.open(a.known) as s:
        k = s.read(1)
        tr = s.transform
    known, scored = k == 1, k >= 0
    cov = np.load(a.cov)

    lines = []

    def add(lid, kind, xy, **kw):
        xy = np.asarray(xy, float)
        if len(xy) < 2:
            return
        mid = point_at(xy, length(xy) / 2)
        lines.append({"id": lid, "kind": kind, "xy": np.round(xy, 1).tolist(), "len_m": round(length(xy), 1),
                      "fold": fold_of(mid[0], mid[1]), **kw})

    for sid, row in lab.iterrows():
        if sid not in by:
            continue
        ans = row["answers"].split("=")[-1]
        cand = strand_line(by[sid], grid)
        src = by[sid]["source"]
        if ans == "fault":
            add("on_" + sid, "online", cand, strand=sid, source=src)
        elif ans == "off" and sid in redrawn:
            add("re_" + sid, "precise", redrawn[sid], strand=sid, source=src)
            add("mv_" + sid, "moved_from", cand, strand=sid, source=src, redraw="re_" + sid)
        elif ans == "not":
            add("no_" + sid, "reject", cand, strand=sid, source=src)
        elif ans == "unsure":
            add("un_" + sid, "unsure", cand, strand=sid, source=src)
    n_extra = 0
    for i, e in enumerate(drawn["extras"]):
        if e.get("near_strand") in skip_near or len(e["line"]) < 2 or length(e["line"]) < 80:
            continue
        add(f"ex_{i}", "precise", e["line"], near_strand=e.get("near_strand"))
        n_extra += 1

    lab_k, n = ndi.label(known, np.ones((3, 3)))
    objs = ndi.find_objects(lab_k)
    for i in range(n):
        sl = objs[i]
        rr, cc = np.nonzero(lab_k[sl] == i + 1)
        if rr.size < 6:
            continue
        st = {"rows": (rr + sl[0].start).tolist(), "cols": (cc + sl[1].start).tolist()}
        add(f"known_{i + 1}", "known", strand_line(st, grid))

    # Ground somebody or something proposed a fault on: never a background negative.
    prop = np.zeros(k.shape, bool)
    for st in tab["strands"]:
        prop[st["rows"], st["cols"]] = True
    for st in json.load(open(a.pool))["strands"]:
        prop[st["rows"], st["cols"]] = True
    g = json.load(open(a.groups))["lines"]
    shapes = [({"type": "LineString", "coordinates": l["xy"]}, 1) for l in g if len(l["xy"]) >= 2]
    shapes += [({"type": "LineString", "coordinates": l["xy"]}, 1) for l in lines if l["kind"] == "precise"]
    prop |= features.rasterize(shapes, out_shape=k.shape, transform=tr, fill=0, dtype="uint8") > 0
    excl = (ndi.distance_transform_edt(~prop) <= 3.0) | (ndi.distance_transform_edt(~known) <= 5.0) | ~scored

    windows = []

    def window(kind, cx, cy, line=None):
        windows.append({"id": f"w{len(windows):05d}", "kind": kind, "cx": round(float(cx), 1), "cy": round(float(cy), 1),
                        "fold": fold_of(cx, cy), "line": line})

    def along(l, spacing, jitter):
        m = max(1, int(round(l["len_m"] / spacing)))
        for j in range(m):
            p = point_at(l["xy"], l["len_m"] * (j + 0.5) / m)
            off = rng.uniform(-jitter, jitter, 2)
            window(l["kind"], p[0] + off[0], p[1] + off[1], l["id"])

    for l in lines:
        if l["kind"] == "precise":
            along(l, 1200.0, 500.0)
            along(l, 1200.0, 500.0)          # twice, at different offsets: these are the scarcest labels
        elif l["kind"] in ("online", "reject"):
            along(l, 2000.0, 500.0)
    kn = [l for l in lines if l["kind"] == "known"]
    w = np.array([l["len_m"] for l in kn])
    for j in rng.choice(len(kn), a.n_known, p=w / w.sum()):
        l = kn[j]
        p = point_at(l["xy"], rng.uniform(0, l["len_m"]))
        off = rng.uniform(-800, 800, 2)
        window("known", p[0] + off[0], p[1] + off[1], l["id"])
    ok = scored & cov & ~excl
    rr, cc = np.nonzero(ok)
    for j in rng.choice(len(rr), a.n_background, replace=False):
        window("background", grid["x0"] + (cc[j] + 0.5) * grid["px_m"], grid["y0"] - (rr[j] + 0.5) * grid["px_m"])

    os.makedirs(a.out, exist_ok=True)
    meta = {"crs": "EPSG:32611", "grid": grid, "window_m": WINDOW_M, "seed": a.seed,
            "sources": {"review": os.path.basename(a.labels), "drawn": os.path.basename(a.lines)},
            "reviewer": "Andrew Laskowski", "review_date": "2026-11-10"}
    json.dump({"meta": meta, "lines": lines, "windows": windows}, open(os.path.join(a.out, "labels.json"), "w"))
    np.savez_compressed(os.path.join(a.out, "mask100.npz"), excl=excl, cov=cov, scored=scored, known=known)
    kinds = pd.Series([l["kind"] for l in lines]).value_counts().to_dict()
    wk = pd.Series([x["kind"] for x in windows]).value_counts().to_dict()
    print("lines", kinds, f"({n_extra} extra faults)")
    print("windows", wk, "total", len(windows))
    print("background-eligible share of scored lidar ground:", round(float(ok.sum() / (scored & cov).sum()), 3))
    print("precise km", round(sum(l["len_m"] for l in lines if l["kind"] == "precise") / 1000, 1),
          "| known km", round(sum(l["len_m"] for l in kn) / 1000, 1))
    f = pd.DataFrame(lines).groupby(["kind", "fold"]).size().unstack(fill_value=0)
    print(f)


if __name__ == "__main__":
    main()
