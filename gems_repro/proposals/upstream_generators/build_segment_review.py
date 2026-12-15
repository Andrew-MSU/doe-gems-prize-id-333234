#!/usr/bin/env python3
"""Build the segment review page: every trace of the best map and of the queued maps, weakest evidence first.

Andrew, Nov 22: "change up the segment drawing page to a segment review page, asking me whether traces
on our queued best submissions (not probes) look real or not. Prioritize candidates with weaker
evidence for review first. I should be able to flag some that look like drainages, non-scarp
topographic breaks, etc."

A trace is one line as it was proposed, before any dashing: a strand of v9.7a, or one connected piece
of a line set the map draws as dashes. A trace is in the review if at least two of its cells are
pixels of one of --maps. Andrew's own scan traces are left out (they are his judgement already).

Order: by tier of the hit rate we expect (measured for the set, or fitted for the strand), lowest
tier first; inside a tier the sources are interleaved in proportion to the pixels each has at stake,
larger traces first. The expected rate and the source stay out of sight on the page unless asked for,
so the verdict is made on the ground alone.

Writes SITE/segments/segments_bundle.json and copies apps/segment_review/index.html and the Leaflet
files beside it. The page is served by scripts/review/serve_scan.py at /segments/ and reads the
base layers of the scan page (SITE/scan/scan_bundle.json).

  python scripts/review/build_segment_review.py [--site data/review/site]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "snap"))
sys.path.insert(0, os.path.join(HERE, "..", "lb"))
import build_probe as BP  # noqa: E402
import trace_geometry as TG  # noqa: E402
import trace_terrain as TT  # noqa: E402
from snap_strands import centre_line  # noqa: E402

LOOP_MASK = "data/probes/parts/part_traces_that_circle_back.tif"
TERRAIN_MASK = "data/probes/parts/part_traces_that_follow_a_drainage_or_a_ridge.tif"
STREAM_MASK = "data/probes/parts/part_traces_that_follow_a_stream_line.tif"
EDGE_MASK = "data/probes/parts/part_traces_that_run_along_the_map_edge.tif"
CELLS = "data/review/segment_cells.npz"

KNOWN = "./data/01-raw-drivendata/existing_faults.tif"
POOL = "data/snap/pool_strands.json"
P = "data/probes/"
Q = "data/upload_queue/2026-11-12_scan_traces/"
MAPS = {"127 (best, 0.3657)": P + "map_stack_two_wide_lidar_scale_lines_end_extensions_crest_scan_dashes_minus_flat_ground_newonly.tif",
        "132 (queued)": P + "map_best_0p3657_with_two_rows_moved_to_four_or_five_confirmation_strands_newonly.tif",
        "133 (withdrawn Nov 23; its lines are set aside)": P + "map_best_0p3657_plus_reader_blind_lineaments_conf2plus_off_flat_ground_dashed_1in3_newonly.tif"}
BASE = P + "probe_v97a_plus_humanstyle_v1_far_newonly.tif"            # v9.7a and the hand-style strands away from it
STACK = P + "parts/part_all_line_sets_in_the_stack.tif"
# source: (name shown on request, line raster, raster to subtract, measured hit rate of the set as lines, what the rate rests on, reviewed)
SOURCES = [
    ("hs", "hand-style strand that v9.7a does not hold", BASE, "V", 0.068, "the set hit 6.8% as lines (ledger row 48)", True),
    ("lp", "lidar-proposed strand", P + "part_best_plus_pool_lidar_proposed_ge_005.tif", BASE, 0.046, "the set earned about 10% per dash pixel, 4.6% as lines (row 73)", True),
    ("ml", "line of the 100 m known-fault model, away from our strands", P + "map_best_plus_known_fault_model_lines_newonly.tif", BASE, 0.048, "the set hit 4.8% as lines (row 71)", True),
    ("cr", "crest line of the filtered favourability surface", Q + "map_best_plus_crest_lines_newonly.tif", BASE, 0.052, "the set hit 5.2% as lines (rows 58 and 68)", True),
    ("sc", "Andrew's own scan trace of November", Q + "map_best_plus_scan_traces_conf23_newonly.tif", BASE, 0.048, "", False),
    ("ll", "line of the lidar-scale known-fault model", P + "parts/part_all_line_sets_plus_lidar_scale_model_lines.tif", STACK, 0.089, "the set hit 8.9% as lines, about 11% off flat ground (row 83)", True),
    ("ex", "500 m continuation past the end of a strand of the 23.3% tier", P + "probe_v97a_strong_tier_ends_extended_5_cells_newonly.tif", "V", 0.056, "the set hit 5.6% as lines (row 81)", True),
    ("rd", "blind line of the reader model (file 133, withdrawn Nov 23, never uploaded)", P + "parts/part_all_line_sets_plus_reader_blind_lineaments_conf2plus.tif", STACK, 0.035, "not measured; on mapped faults the reader's lines fall 2 to 3 times as often as chance", True),
]
TIERS = (0.055, 0.08, 0.12, 0.20)          # upper edges of the expected-rate tiers; above the last is the top tier


def rd(path):
    with rasterio.open(path) as s:
        return np.nan_to_num(s.read(1).astype("float32")) > 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="data/review/site")
    ap.add_argument("--app", default="apps/segment_review/index.html")
    a = ap.parse_args()
    with rasterio.open(KNOWN) as s:
        tr = s.transform
    xy = lambda r, c: [int(round(tr.c + (c + 0.5) * tr.a)), int(round(tr.f + (r + 0.5) * tr.e))]
    M = np.zeros(rd(BASE).shape, bool)
    for p in MAPS.values():
        M |= rd(p)
    near1 = lambda cells: {(r + dr, c + dc) for r, c in cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)}

    segs, cells_of = [], {}                 # cells_of: the grid cells each trace is drawn on (strands: one cell either side too)
    # strands of v9.7a
    pool = json.load(open(POOL))["strands"]
    strands = [s for s in pool if s["source"] == "v97a"]
    V = np.zeros(M.shape, bool)
    for s in strands:
        V[s["rows"], s["cols"]] = True
    rates = pd.read_csv("data/snap/v97a_strand_rates_shared.csv", dtype={"id": str}).set_index("id")
    fl = pd.read_csv("data/snap/v97a_strand_flags.csv", dtype={"id": str}).set_index("id")
    rv = pd.read_csv("data/snap/v97a_blind_review.csv", dtype={"id": str}).set_index("id")
    names = {"strong": "23.3% tier", "oct": "October trace", "nov": "November trace", "crest": "crest line", "model": "100 m model line"}
    for s in strands:
        cells = list(zip(s["rows"], s["cols"]))
        drawn = sum(1 for r, c in near1(cells) if 0 <= r < M.shape[0] and 0 <= c < M.shape[1] and M[r, c])
        if drawn < 2:
            continue
        i = s["id"]
        nb = np.array(sorted(near1(cells)))
        cells_of["st_" + i] = (nb[:, 0], nb[:, 1])
        have = [n for k, n in names.items() if fl.at[i, k] == 1]
        cls = str(rv.at[i, "cls"]).replace("_", " ") if i in rv.index else "unread"
        segs.append({"id": "st_" + i, "src": "st", "n": len(cells), "drawn": int(drawn), "est": round(float(rates.at[i, "rate"]), 4),
                     "ev": f"strand of v9.7a; {len(have)} of 5 confirmations" + (" (" + ", ".join(have) + ")" if have else "") +
                           f"; reader model's review: {cls}; fitted hit rate {rates.at[i, 'rate']:.0%}",
                     "pts": [xy(int(r), int(c)) for r, c in centre_line(np.asarray(s["rows"]), np.asarray(s["cols"])).astype(int)]})
    print(f"strands of v9.7a in the maps: {sum(1 for x in segs)} of {len(strands)}")

    dv = ndi.distance_transform_edt(~V)
    claimed = set()
    rasters = {"V": V}
    for code, name, path, minus, est, basis, reviewed in SOURCES:
        sub = rasters.get(minus) if minus in rasters else rd(minus)
        rasters.setdefault(minus, sub)
        lines = rd(path) & ~sub
        if code != "ex":
            lines &= dv > 2                                   # pieces along a strand belong to the strand
        lab, n = ndi.label(lines, np.ones((3, 3)))
        kept = px = 0
        for k, sl in enumerate(ndi.find_objects(lab), 1):
            rr, cc = np.nonzero(lab[sl] == k)
            rr, cc = rr + sl[0].start, cc + sl[1].start
            drawn = int(M[rr, cc].sum())
            if drawn < 2 or rr.size < 3:
                continue
            cells = set(zip(rr.tolist(), cc.tolist()))
            if len(cells & claimed) >= 0.5 * len(cells):       # the same line under an earlier source
                continue
            claimed |= near1(cells)
            if not reviewed:
                continue
            path_ = centre_line(rr, cc).astype(int)
            r0, c0 = int(path_[0][0]), int(path_[0][1])
            cells_of[f"{code}_r{r0:04d}c{c0:04d}"] = (rr, cc)
            segs.append({"id": f"{code}_r{r0:04d}c{c0:04d}", "src": code, "n": int(rr.size), "drawn": drawn, "est": est,
                         "ev": f"{name}; {basis}", "pts": [xy(int(r), int(c)) for r, c in path_]})
            kept += 1; px += drawn
        print(f"{code}: {name}: {n} pieces, {kept} in the maps and for review, {px:,} map pixels")

    # geometry: traces that circle back on themselves are set aside (trace_geometry.py; Andrew, Nov 23)
    known, scored, prof, _ = BP.read_known(KNOWN)
    loop_mask = np.zeros(M.shape, bool)
    for s in segs:
        m = TG.measures(s["pts"])
        s["st"], s["rv"], s["loop"] = round(m["straight"], 2), int(round(m["reversal"])), int(TG.circles_back(m))
        if s["loop"]:
            rr, cc = cells_of[s["id"]]
            ok = (rr >= 0) & (rr < M.shape[0]) & (cc >= 0) & (cc < M.shape[1])
            loop_mask[rr[ok], cc[ok]] = True
    loops = [s for s in segs if s["loop"]]
    BP.write_newonly(LOOP_MASK, loop_mask & scored & ~known, prof)
    print(f"\ncircle back (at least {TG.MIN_KM} km long; straightness under {TG.STRAIGHT_MAX} or first and last thirds {TG.REVERSAL_MIN:.0f} degrees or more apart): "
          f"{len(loops)} traces, {sum(s['drawn'] for s in loops):,} map pixels; by source " +
          ", ".join(f"{k} {v}" for k, v in pd.Series([s['src'] for s in loops]).value_counts().items()) + f"; mask {LOOP_MASK}")

    # terrain: traces that follow a drainage or a ridge crest (trace_terrain.py; Andrew, Nov 23). Only traces we expect to
    # hit under 12% are set aside on it: a well-confirmed strand along a valley stays in the map and in the review.
    terr_mask = np.zeros(M.shape, bool)
    for s in segs:
        m = TT.measures(s["pts"])
        s["vs"] = round(m["valley"], 2) if np.isfinite(m["valley"]) else None
        s["rs"] = round(m["ridge"], 2) if np.isfinite(m["ridge"]) else None
        s["aside"] = "loop" if s["loop"] else ""
        f = TT.follows(m)
        if f and not s["aside"] and s["est"] < TIERS[2]:
            s["aside"] = f
            rr, cc = cells_of[s["id"]]
            ok = (rr >= 0) & (rr < M.shape[0]) & (cc >= 0) & (cc < M.shape[1])
            terr_mask[rr[ok], cc[ok]] = True
    BP.write_newonly(TERRAIN_MASK, terr_mask & scored & ~known, prof)
    for why in ("valley", "ridge"):
        G = [s for s in segs if s["aside"] == why]
        print(f"follow a {'drainage' if why == 'valley' else 'ridge crest'} (the ground rises, or falls, on both sides for {TT.SHARE:.0%} or more of the trace; expected under {TIERS[2]:.0%}): "
              f"{len(G)} traces, {sum(s['drawn'] for s in G):,} map pixels; by source " + ", ".join(f"{k} {v}" for k, v in pd.Series([s['src'] for s in G]).value_counts().items()))
    print(f"mask {TERRAIN_MASK}")

    # flow map: traces that run along a stream line (trace_terrain.stream_shares; Andrew's idea of Nov 23). Among the traces
    # the three rules above leave, and again only those expected under 12%. Its own mask, so an upload can measure it alone.
    stream_mask = np.zeros(M.shape, bool)
    for s in segs:
        s["ss"] = None
        if s["aside"] or s["est"] >= TIERS[2]:
            continue
        m = TT.stream_follow(s["pts"])
        v = m[f"stream{TT.STREAM_CELLS}"]
        s["ss"] = round(v, 2) if np.isfinite(v) else None
        if TT.follows_stream(m):
            s["aside"] = "stream"
            rr, cc = cells_of[s["id"]]
            ok = (rr >= 0) & (rr < M.shape[0]) & (cc >= 0) & (cc < M.shape[1])
            stream_mask[rr[ok], cc[ok]] = True
    BP.write_newonly(STREAM_MASK, stream_mask & scored & ~known, prof)
    G = [s for s in segs if s["aside"] == "stream"]
    print(f"follow a stream line (a stream gathering {TT.STREAM_CELLS * 0.04:.0f} ha or more runs under {TT.STREAM_SHARE:.0%} or more of the trace, the same way; expected under {TIERS[2]:.0%}; "
          f"not caught by the rules above): {len(G)} traces, {sum(s['drawn'] for s in G):,} map pixels; by source " +
          ", ".join(f"{k} {v}" for k, v in pd.Series([s['src'] for s in G]).value_counts().items()) + f"; mask {STREAM_MASK}")

    # map edge: traces that run along the edge of the contest area, or a line drawn from the lidar along the edge of the
    # lidar (trace_geometry.along_edge; Andrew, Nov 23, 1:35 PM: "lidar traces also need a map edge filter for traces that run
    # nearly perfectly parallel to the contest area boundary"). Among the traces the rules above leave, expected under 12%.
    edge_mask = np.zeros(M.shape, bool)
    for s in segs:
        if s["aside"] or s["est"] >= TIERS[2]:
            continue
        if TG.runs_along_edge(TG.along_edge(s["pts"]), lidar_line=s["src"] in TG.LIDAR_SOURCES):
            s["aside"] = "edge"
            rr, cc = cells_of[s["id"]]
            ok = (rr >= 0) & (rr < M.shape[0]) & (cc >= 0) & (cc < M.shape[1])
            edge_mask[rr[ok], cc[ok]] = True
    BP.write_newonly(EDGE_MASK, edge_mask & scored & ~known, prof)
    G = [s for s in segs if s["aside"] == "edge"]
    print(f"run along the map edge ({TG.EDGE_SHARE:.0%} or more of the trace within {TG.EDGE_NEAR_M:.0f} m of the contest area's edge, or of the lidar's for a "
          f"lidar line, and within {TG.EDGE_ANGLE:.0f} degrees of its direction; expected under {TIERS[2]:.0%}; not caught above): {len(G)} traces, "
          f"{sum(s['drawn'] for s in G):,} map pixels; by source " + ", ".join(f"{k} {v}" for k, v in pd.Series([s['src'] for s in G]).value_counts().items()) + f"; mask {EDGE_MASK}")

    # the reader model's own lines: file 133 was withdrawn on Nov 23 (Andrew judged 60 of them, called 59 not real and
    # decided at 1 PM to withdraw the file and drop the rest from his queue). Those no rule caught leave the queue
    # under their own reason; they stay in the bundle so that the verdicts already given keep their trace.
    for s in segs:
        if s["src"] == "rd" and not s["aside"]:
            s["aside"] = "reader"
    print(f"the reader model's own lines (file 133, withdrawn): {sum(1 for s in segs if s['src'] == 'rd')} traces, all out of the queue, "
          f"{sum(1 for s in segs if s['aside'] == 'reader')} of them under the reason 'reader'")

    # order: tier of expected rate, then sources interleaved by the pixels each has at stake, larger first
    T = pd.DataFrame([{k: s[k] for k in ("id", "src", "n", "drawn", "est")} for s in segs])
    T["tier"] = np.searchsorted(TIERS, T.est.values, side="right")
    T = T.sort_values(["tier", "src", "drawn", "id"], ascending=[True, True, False, True])
    cum = T.groupby(["tier", "src"]).drawn.cumsum() - T.drawn
    T["key"] = cum / T.groupby(["tier", "src"]).drawn.transform("sum")
    T = T.sort_values(["tier", "key", "src", "id"]).reset_index(drop=True)
    by = {s["id"]: s for s in segs}
    ordered = []
    for i, row in T.iterrows():
        s = by[row.id]
        s["tier"] = int(row.tier)
        ordered.append(s)
    src_names = {"st": "strand of v9.7a"}
    src_names.update({c: n for c, n, *_ in SOURCES})
    summary = T.groupby(["tier", "src"]).agg(traces=("id", "size"), map_px=("drawn", "sum")).reset_index()
    print("\nreview order, by tier of expected hit rate (upper edges", TIERS, "):")
    for t, G in summary.groupby("tier"):
        print(f"  tier {t}: {int(G.traces.sum()):,} traces, {int(G.map_px.sum()):,} map pixels: " + ", ".join(f"{r.src} {r.traces} ({r.map_px:,} px)" for r in G.itertuples()))

    # the grid cells of every trace, for the step that applies the verdicts to a map (apply_segment_review.py)
    ids = [s["id"] for s in ordered]
    lens = [len(cells_of[i][0]) for i in ids]
    np.savez_compressed(CELLS, ids=np.array(ids), start=np.r_[0, np.cumsum(lens)].astype(np.int64),
                        rows=np.concatenate([np.asarray(cells_of[i][0]) for i in ids]).astype(np.int32),
                        cols=np.concatenate([np.asarray(cells_of[i][1]) for i in ids]).astype(np.int32))

    out = os.path.join(a.site, "segments")
    os.makedirs(out, exist_ok=True)
    bundle = {"meta": {"built": time.strftime("%Y-%m-%d %H:%M"), "crs": "EPSG:32611", "zone_lon0": -117.0, "maps": list(MAPS),
                       "tiers": list(TIERS), "sources": src_names,
                       "order": "tier of expected hit rate, lowest first; inside a tier the sources interleaved by map pixels at stake, larger traces first",
                       "set_aside": {"rule": f"circles back: at least {TG.MIN_KM} km long, and straightness (end to end over length) under {TG.STRAIGHT_MAX} "
                                             f"or first and last thirds {TG.REVERSAL_MIN:.0f} degrees or more apart", "traces": len(loops),
                                     "terrain_rule": f"follows a drainage or a ridge crest: on both sides the ground rises, or falls, away from the trace for {TT.SHARE:.0%} "
                                                     f"or more of its length (slopes of similar size, 30 to 260 m out); only traces expected under {TIERS[2]:.0%}",
                                     "valley": sum(1 for s in segs if s["aside"] == "valley"), "ridge": sum(1 for s in segs if s["aside"] == "ridge"),
                                     "stream_rule": f"follows a stream line: a stream gathering {TT.STREAM_CELLS * 0.04:.0f} ha or more on the 20 m lidar runs under "
                                                    f"{TT.STREAM_SHARE:.0%} or more of the trace, the same way; only traces expected under {TIERS[2]:.0%}",
                                     "stream": sum(1 for s in segs if s["aside"] == "stream"),
                                     "edge_rule": f"runs along the map edge: {TG.EDGE_SHARE:.0%} or more of the trace within {TG.EDGE_NEAR_M:.0f} m of the edge of the contest "
                                                  f"area (or of the lidar, for a line drawn from the lidar) and within {TG.EDGE_ANGLE:.0f} degrees of its direction; "
                                                  f"only traces expected under {TIERS[2]:.0%}",
                                     "edge": sum(1 for s in segs if s["aside"] == "edge"),
                                     "reader_rule": "a line of the reader model: file 133 was withdrawn on Nov 23 after Andrew called 59 of 60 not real",
                                     "reader": sum(1 for s in segs if s["aside"] == "reader")},
                       "script": "scripts/review/build_segment_review.py"},
              "segments": ordered}
    for name, write in (("segments_bundle.json", lambda p: json.dump(bundle, open(p, "w"), separators=(",", ":"))), ("index.html", lambda p: shutil.copyfile(a.app, p))):
        tmp = os.path.join(out, name + ".tmp")              # written beside and swapped in: the page may be open while this runs
        write(tmp)
        os.replace(tmp, os.path.join(out, name))
    vend = os.path.join(os.path.dirname(a.app), "..", "scan_trace", "vendor")
    shutil.copytree(vend, os.path.join(out, "vendor"), dirs_exist_ok=True)
    print(f"\n{len(ordered):,} traces -> {out}/segments_bundle.json ({os.path.getsize(os.path.join(out, 'segments_bundle.json')) / 1e6:.1f} MB); page copied to {out}/index.html")


if __name__ == "__main__":
    main()
