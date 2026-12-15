#!/usr/bin/env python3
"""Cut lidar windows and rasterise the labels onto them, for training the scarp model.

For every window in labels.json: elevation at --res metres (window_m across), plus four label rasters.
  tgt    uint8   255 x exp(-d^2 / 2 sigma^2), d = distance to a line the reviewer drew
  cls    uint8   what the pixel is evidence of:
                   0 unknown (no loss)          1 on or beside a drawn line (soft target `tgt`)
                   2 flank of a drawn line: 45-150 m to the side, not beyond its ends (negative)
                   3 along a rejected candidate, within 75 m (negative)
                   4 along a candidate the reviewer moved, where his line is over 100 m away (negative)
                   5 ground nobody ever proposed a fault on (weak negative)
                   6 inside a "there is a scarp somewhere here" zone (see seg)
  seg    uint16  zone ids: 200 m pieces of accepted candidates (60 m to each side) and of mapped
                 faults (250 m to each side). The loss asks for one scarp per zone, not for a place.
  lfold  uint8   spatial fold of the line a labelled pixel came from (255 none), so a held-out
                 line can be blanked in a training window that happens to contain it
Also writes one elevation box per reviewed candidate (eval/), for held-out scoring.

  python scripts/scarpnet/windows.py --labels data/scarpnet/labels --lidar data/lidar4m --out ./data/work/store8m --res 8
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geo import mosaic, tile_index  # noqa: E402
from lines import stations, target_offsets  # noqa: E402

SIGMA_M = 15.0
CORE_M, FLANK_M = 45.0, 150.0
REJECT_M, MOVED_M, MOVED_FAR_M = 75.0, 40.0, 100.0
ZONE_M = {"online": 60.0, "known": 250.0}
CHUNK_STATIONS = 8          # 8 x 25 m = 200 m pieces
ONLINE_ID0 = 30000          # zone ids at or above this belong to accepted candidates
EVAL_PAD_M, EVAL_MAX_M = 700.0, 6000.0


def bbox(xy):
    xy = np.asarray(xy)
    return xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()


def prepare(lines):
    """Per-line geometry reused by every window: bounding boxes, zone pieces, moved-from pieces."""
    by = {l["id"]: l for l in lines}
    for l in lines:
        l["bbox"] = bbox(l["xy"])
        if l["kind"] in ZONE_M:
            st, _ = stations(l["xy"], 25.0)
            l["pieces"] = [st[i:i + CHUNK_STATIONS + 1] for i in range(0, max(len(st) - 1, 1), CHUNK_STATIONS)]
            l["pieces"] = [p for p in l["pieces"] if len(p) >= 2]
        if l["kind"] == "moved_from":
            st, nv = stations(l["xy"], 25.0)
            offs = np.array([-600.0, 600.0])
            t = target_offsets(st, nv, offs, by[l["redraw"]]["xy"]) if len(st) >= 2 else np.array([])
            keep = np.isfinite(t) & (np.abs(t) >= MOVED_FAR_M)
            runs, cur = [], []
            for p, kf in zip(st, keep):
                if kf:
                    cur.append(p)
                else:
                    if len(cur) >= 2:
                        runs.append(np.array(cur))
                    cur = []
            if len(cur) >= 2:
                runs.append(np.array(cur))
            l["pieces"] = runs
    return by


def rasterise_labels(lines, x0, y1, res, n, excl, grid, valid):
    tr = from_origin(x0, y1, res, res)
    x1, y0 = x0 + n * res, y1 - n * res
    pad = 300.0
    near = [l for l in lines if not (l["bbox"][2] < x0 - pad or l["bbox"][0] > x1 + pad or l["bbox"][3] < y0 - pad or l["bbox"][1] > y1 + pad)]

    def burn(shapes, dtype="uint8"):
        if not shapes:
            return np.zeros((n, n), dtype)
        return features.rasterize(shapes, out_shape=(n, n), transform=tr, fill=0, dtype=dtype)

    def geom(xy):
        return {"type": "LineString", "coordinates": np.asarray(xy).tolist()}

    cls = np.zeros((n, n), "uint8")
    tgt = np.zeros((n, n), "uint8")
    seg = np.zeros((n, n), "uint16")
    lfold = np.full((n, n), 255, "uint8")

    # 5: ground nobody proposed a fault on
    cx = x0 + (np.arange(n) + 0.5) * res
    cy = y1 - (np.arange(n) + 0.5) * res
    gc = np.clip(((cx - grid["x0"]) // grid["px_m"]).astype(int), 0, excl.shape[1] - 1)
    gr = np.clip(((grid["y0"] - cy) // grid["px_m"]).astype(int), 0, excl.shape[0] - 1)
    cls[~excl[np.ix_(gr, gc)]] = 5

    # 6: zones
    # ids 1..ONLINE_ID0-1 are mapped-fault zones, ids from ONLINE_ID0 are accepted-candidate zones
    shapes, rad, sfold = [], np.zeros(65536), np.full(65536, 255, "uint8")
    nxt = {"known": 1, "online": ONLINE_ID0}
    for l in near:
        if l["kind"] in ZONE_M:
            for p in l["pieces"]:
                i = nxt[l["kind"]]
                if i >= (ONLINE_ID0 if l["kind"] == "known" else 65535):
                    continue
                nxt[l["kind"]] += 1
                shapes.append((geom(p), i))
                rad[i] = ZONE_M[l["kind"]]
                sfold[i] = l["fold"]
    if shapes:
        sl = burn(shapes, "int32")
        if sl.any():
            d, (iy, ix) = ndi.distance_transform_edt(sl == 0, sampling=res, return_indices=True)
            ids = sl[iy, ix]
            inz = d <= rad[ids]
            ids = np.where(inz, ids, 0)
            # a zone cut by the window edge may have lost its scarp: keep zones that are mostly inside
            cnt = np.bincount(ids.ravel(), minlength=65536)
            expect = (CHUNK_STATIONS * 25.0) * 2 * rad / res ** 2
            good = cnt >= 0.6 * expect
            good[0] = False
            ids = np.where(good[ids], ids, 0)
            seg = ids.astype("uint16")
            cls[ids > 0] = 6
            lfold[ids > 0] = sfold[ids][ids > 0]

    def band(kind, radius, code, use_pieces=False):
        shp = []
        for l in near:
            if l["kind"] != kind:
                continue
            for p in (l["pieces"] if use_pieces else [l["xy"]]):
                shp.append((geom(p), l["fold"] + 1))
        if not shp:
            return
        b = burn(shp)
        if not b.any():
            return
        d, (iy, ix) = ndi.distance_transform_edt(b == 0, sampling=res, return_indices=True)
        m = d <= radius
        cls[m] = code
        seg[m] = 0
        lfold[m] = (b[iy, ix] - 1)[m]

    band("reject", REJECT_M, 3)
    band("moved_from", MOVED_M, 4, use_pieces=True)

    # 1 and 2: lines the reviewer drew
    shp, ends = [], []
    for l in near:
        if l["kind"] == "precise":
            shp.append((geom(l["xy"]), l["fold"] + 1))
            ends += [l["xy"][0], l["xy"][-1]]
    if shp:
        b = burn(shp)
        if b.any():
            e = np.zeros((n, n), bool)
            for ex, ey in ends:
                c, r = int((ex - x0) // res), int((y1 - ey) // res)
                if 0 <= r < n and 0 <= c < n:
                    e[r, c] = True
            d, (iy, ix) = ndi.distance_transform_edt(b == 0, sampling=res, return_indices=True)
            # pixels nearest to a line end lie beyond it: the fault may continue there unseen
            beyond = ndi.binary_dilation(e, iterations=1)[iy, ix] & (d > 8.0)
            core = (d <= CORE_M) & ~beyond
            flank = (d > CORE_M) & (d <= FLANK_M) & ~beyond
            unknown = (d <= FLANK_M) & beyond
            fold_here = b[iy, ix] - 1
            g = np.exp(-d ** 2 / (2 * SIGMA_M ** 2))
            tgt[core] = np.round(255 * g[core]).astype("uint8")
            cls[flank & (cls != 6)] = 2          # a flank never overrides an accepted or mapped zone
            lfold[flank & (cls == 2)] = fold_here[flank & (cls == 2)]
            cls[unknown & (cls != 6)] = 0
            cls[core] = 1
            seg[core] = 0
            lfold[core] = fold_here[core]
    cls[~valid] = 0
    seg[~valid] = 0
    return tgt, cls, seg, lfold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="folder with labels.json and mask100.npz")
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N windows of each kind (smoke test)")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()

    L = json.load(open(os.path.join(a.labels, "labels.json")))
    m100 = np.load(os.path.join(a.labels, "mask100.npz"))
    excl, grid = m100["excl"], L["meta"]["grid"]
    lines, wins = L["lines"], L["windows"]
    prepare(lines)
    if a.limit:
        seen, keep = {}, []
        for w in wins:
            seen[w["kind"]] = seen.get(w["kind"], 0) + 1
            if seen[w["kind"]] <= a.limit:
                keep.append(w)
        wins = keep
    n = int(round(L["meta"]["window_m"] / a.res))
    N = len(wins)
    os.makedirs(a.out, exist_ok=True)
    idx = tile_index(a.lidar)
    mm = lambda name, dt: np.lib.format.open_memmap(os.path.join(a.out, name + ".npy"), mode="w+", dtype=dt, shape=(N, n, n))
    elev, tgt, cls, seg, lfold = mm("elev", "float32"), mm("tgt", "uint8"), mm("cls", "uint8"), mm("seg", "uint16"), mm("lfold", "uint8")
    cover = np.zeros(N, "float32")

    def one(i):
        w = wins[i]
        x0, y1 = w["cx"] - n * a.res / 2, w["cy"] + n * a.res / 2
        z = mosaic(idx, x0, y1, a.res, n)
        valid = np.isfinite(z)
        cover[i] = valid.mean()
        t, c, s, f = rasterise_labels(lines, x0, y1, a.res, n, excl, grid, valid)
        elev[i], tgt[i], cls[i], seg[i], lfold[i] = z, t, c, s, f
        return i

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for j, _ in enumerate(ex.map(one, range(N)), 1):
            if j % 200 == 0 or j == N:
                print(f"{j}/{N} windows, {time.time() - t0:.0f} s", flush=True)
    for arr in (elev, tgt, cls, seg, lfold):
        arr.flush()
    meta = {"res": a.res, "n": n, "windows": [{**w, "x0": w["cx"] - n * a.res / 2, "y1": w["cy"] + n * a.res / 2,
                                               "cover": round(float(cover[i]), 3)} for i, w in enumerate(wins)]}
    json.dump(meta, open(os.path.join(a.out, "windows.json"), "w"))
    share = {int(c): round(float((cls[:] == c).mean()), 4) for c in range(7)}
    print("class shares of all window pixels:", share)

    if not a.no_eval:
        ev = os.path.join(a.out, "eval")
        os.makedirs(ev, exist_ok=True)
        cands = [l for l in lines if l["kind"] in ("online", "moved_from", "reject", "unsure")]
        if a.limit:
            cands = cands[:a.limit * 4]

        def box(l):
            bx0, by0, bx1, by1 = l["bbox"]
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            wd = min(bx1 - bx0 + 2 * EVAL_PAD_M, EVAL_MAX_M)
            ht = min(by1 - by0 + 2 * EVAL_PAD_M, EVAL_MAX_M)
            nx, ny = int(np.ceil(wd / a.res / 32) * 32), int(np.ceil(ht / a.res / 32) * 32)
            x0, y1 = cx - nx * a.res / 2, cy + ny * a.res / 2
            z = mosaic(idx, x0, y1, a.res, nx, ny)
            np.savez(os.path.join(ev, l["id"] + ".npz"), elev=z, x0=x0, y1=y1, res=a.res)
            return float(np.isfinite(z).mean())

        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            cov = list(ex.map(box, cands))
        print(f"{len(cands)} evaluation boxes, {time.time() - t0:.0f} s, {sum(c < 0.7 for c in cov)} with under 70% lidar")


if __name__ == "__main__":
    main()
