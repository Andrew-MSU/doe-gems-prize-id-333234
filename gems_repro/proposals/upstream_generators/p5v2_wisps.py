"""v2 = v1 + wisp connector rule (Andrew 2026-10-20 2:16 PM): faint q ridges traced when they link two anchors
(known fault body/endpoint zone or P5/v1 trace) or run >= SOLO_PX from one anchor. Relaxed thresholds relative to
local background. Same rules: added >10 px from known faults, >5 px inside edge, >2 px from existing traces, Reno empty.
Usage: p5_aggr_wisps.py sweep | build REL COH SOLO
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p5_variants as pv, derive_traces_q as dq, derive_uncapped_p3 as p3
from decode.trace import ridge_fields
from skimage.morphology import skeletonize
S8 = np.ones((3, 3), bool); EDGE_PX = 5; GAP = 2
V1 = pv.CAND / "u4d_p5_aggr_lineament_v1.tif"; V1_SHA = "610cfef2d14ef4be3021ffacc91d28138e02152fca0781cbe55bb3469dbb61d3"
OUT = pv.CAND / "u4d_p5_aggr_lineament_v2.tif"
BOXES = {"A_NW-SE_oval": (620, 990, 200, 480), "B_N-S_oval": (480, 900, 480, 620)}  # row0,row1,col0,col1

def oriented_ridges(q, valid, L=21, n_dir=16, off=3):
    """Line-integrated ridge contrast: D=q(s1.5)-bg(s8) averaged along a 2.1 km line at each of n_dir strikes, minus the
    mean of the two parallel lines `off` px either side. Faint but straight wisps add up along strike; blobs and noise don't.
    crest = non-max suppression across strike; coh = (max-mean)/(max-min) over directions (anisotropy)."""
    import math
    from decode.trace import line_kernel
    D = dq.gaussian_smooth_valid(q, valid, 1.5) - dq.gaussian_smooth_valid(q, valid, 8.0)
    D = np.where(valid, D, 0.0)
    R = []
    for k in range(n_dir):
        t = math.pi * k / n_dir
        Rk = ndimage.convolve(D, line_kernel(t, L), mode="constant")
        nr, nc = int(round(off * math.cos(t))), int(round(-off * math.sin(t)))  # perpendicular offset (row, col)
        side = 0.5 * (np.roll(Rk, (nr, nc), (0, 1)) + np.roll(Rk, (-nr, -nc), (0, 1)))
        R.append((Rk - side).astype(np.float32))
    R = np.stack(R); kmax = R.argmax(0); Rm = R.max(0)
    crest = np.zeros_like(valid)
    for k in range(n_dir):
        t = math.pi * k / n_dir; nr, nc = int(round(math.cos(t))), int(round(-math.sin(t)))
        m = (kmax == k)
        crest |= m & (Rm >= np.roll(Rm, (nr, nc), (0, 1))) & (Rm >= np.roll(Rm, (-nr, -nc), (0, 1)))
    sd = np.sqrt(np.maximum(dq.gaussian_smooth_valid(np.where(valid, Rm, 0) ** 2, valid, 25.0), 1e-9))
    coh = (Rm - R.mean(0)) / np.maximum(Rm - R.min(0), 1e-9)
    return {"crest": crest & valid & (Rm > 0), "coh": coh.astype(np.float32), "rel": (Rm / sd).astype(np.float32)}

def setup():
    inp = pv.load_inputs()
    assert dq.h.sha256_file(V1) == V1_SHA
    v1 = pv.read_binary(V1); p5b = pv.read_binary(pv.P5_TIF)
    q, valid = inp["q"], inp["valid"]
    f = oriented_ridges(np.asarray(q, np.float64), valid)
    return inp, f, v1, p5b

def wisps(inp, f, v1, rel, coh, solo_px, anchor_dk=13, shadow_rule=True):
    far = inp["far"]
    inner = ndimage.distance_transform_edt(np.pad(inp["valid"], 1))[1:-1, 1:-1] > EDGE_PX
    dv = ndimage.distance_transform_edt(~v1)
    cand = f["crest"] & far & inner & (f["rel"] >= rel) & (f["coh"] >= coh) & (dv > 5)
    # tolerate along-crest gaps up to ~2*GAP px: group crest fragments through a GAP-px dilation, trace the group's centreline
    grp = ndimage.binary_dilation(cand, S8, iterations=GAP) & far & inner & (dv > 5)
    lab, n = ndimage.label(grp, structure=S8)
    # anchors: known-fault zone (11-13 px from a fault, just outside the exclusion) and existing traces (3-4 px)
    # separate anchors: each known-fault component owns its 13-px zone (nearest-fault assignment); each v1 trace its 7-px zone
    flab, nf = ndimage.label(ndimage.binary_dilation(inp["F"], S8, iterations=3), structure=S8)  # one anchor per fault (bridge dashed/broken segments <=6 px)
    flab = flab * inp["F"]
    _, (fi, fj) = ndimage.distance_transform_edt(flab == 0, return_indices=True)
    vlab, _ = ndimage.label(v1, structure=S8)
    _, (vi, vj) = ndimage.distance_transform_edt(vlab == 0, return_indices=True)
    alab = np.where(dv <= 7, vlab[vi, vj] + nf, np.where(inp["dk"] <= anchor_dk, flab[fi, fj], 0))
    _, (gi, gj) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    glab = lab[gi, gj]  # nearest group, no max-label bias
    touch = ndimage.binary_dilation(grp, S8) & (alab > 0)
    pairs = np.unique(np.stack([glab[touch], alab[touch]]), axis=1)
    pairs = pairs[:, pairs[0] > 0]
    nanch = np.bincount(pairs[0], minlength=n + 1)
    sizes = np.bincount(lab[cand], minlength=n + 1)  # crest px in group
    gdk = ndimage.median(inp["dk"], lab * cand, index=np.arange(n + 1))  # crest px only
    leaves = np.nan_to_num(np.asarray(gdk, float)) > 20  # wisp must leave the fault-flank zone, not shadow a known fault
    if not shadow_rule: leaves[:] = True
    keep = leaves & (((nanch >= 2) & (sizes >= 10)) | ((nanch >= 1) & (sizes >= solo_px))); keep[0] = False
    sk = np.asarray(skeletonize(keep[lab] & grp), bool)
    recs = dq.straighten_skeleton(sk, inp["T"])
    add = dq.render_lines([r["geom"] for r in recs], sk.shape, inp["T"]) & inner & far & ~inp["reno"] & (dv > 5)
    return add, recs, {"connectors_2anchor": int((keep & (nanch >= 2)).sum()), "solo_1anchor": int((keep & (nanch == 1)).sum())}

def inbox(m):
    return {k: int(m[a:b, c:d].sum()) for k, (a, b, c, d) in BOXES.items()}

if __name__ == "__main__":
    inp, f, v1, p5b = setup()
    if sys.argv[1] == "sweep":
        for rel in (1.0, 1.3, 1.6):
            for coh in (0.5, 0.6):
                a, r, c = wisps(inp, f, v1, rel, coh, 30)
                print(rel, coh, int(a.sum()), round(a.sum() / v1.sum() * 100, 1), "%", c, inbox(a), round(float(np.median(inp["q"][a])), 3), flush=True)
    else:
        rel, coh, solo = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
        a, recs, c = wisps(inp, f, v1, rel, coh, solo)
        pred = (v1 | a) & inp["valid"] & ~inp["reno"]
        dq.write_map(OUT, pred, inp["valid"], inp["profile"])
        import build_p5_variants as bv
        g, tiles, n = bv.gates(OUT, inp)
        dig = hashlib.sha256(OUT.read_bytes()).hexdigest(); Path(str(OUT) + ".sha256").write_text(f"{dig}  {OUT.name}\n")
        dk = inp["dk"][a]; bands = {k: int(((dk > lo) & (dk <= hi)).sum()) for k, lo, hi in (("10-20px", 10, 20), ("20-50px", 20, 50), ("50-100px", 50, 100), (">100px", 100, 1e9))}
        dv = ndimage.distance_transform_edt(~v1)[a]
        side = {"file": str(OUT), "sha256": dig, "positives": n, "v1_px": int(v1.sum()), "p5_px": int(p5b.sum()), "added_vs_v1": int(a.sum()),
                "added_vs_p5": int(n - p5b.sum()), "all_v1_kept": bool((pred & v1).sum() == v1.sum()), "params": {"rel": rel, "coh": coh, "solo_px": solo},
                "comp": c, "added_km": round(sum(r["length_m"] for r in recs) / 1000, 1), "added_known_fault_bands": bands,
                "added_dist_to_v1": {"<=2px": int((dv <= 2).sum()), "3-10px": int(((dv > 5) & (dv <= 10)).sum()), ">10px": int((dv > 10).sum())},
                "circled_boxes_added_px": inbox(a), "boxes_rc": BOXES, "median_q_added": float(np.median(inp["q"][a])),
                "gates": g, "all_gates_pass": all(g.values()), "uses_human_traces": False, "basin_mask": False}
        np.save("/workspace/candidates/p5_aggr/v2_added.npy", a)
        Path(str(OUT) + ".json").write_text(json.dumps(side, indent=1)); print(json.dumps(side, indent=1))
