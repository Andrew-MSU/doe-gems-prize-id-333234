"""P5 aggressive-lineament variant (Andrew 2026-10-20): P5 + traces along coherent favorability-q lineaments P5 skipped.
Keeps every P5 pixel. Added pixels: q crest & far(>10px known, ~Reno) & E >= CONT & ridge coherence >= COH,
skeletonized; a component is kept if it touches/extends a P5 trace (along-strike extension, >= EXT_MIN px)
or is a standalone long lineament (>= LONG_MIN px skeleton, i.e. >= ~2.5-3 km) with mean coh >= COH_MEAN.
No basin masks, no hand traces. Usage: p5_aggr_lineament.py sweep | build CONT COH LONG EXT
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import p5_variants as pv, derive_traces_q as dq, derive_uncapped_p3 as p3
from decode.trace import ridge_fields
from skimage.morphology import skeletonize
EDGE_PX = 5
S8 = np.ones((3, 3), bool)
OUT = pv.CAND / "u4d_p5_aggr_lineament_v1.tif"

def setup():
    inp = pv.load_inputs(); f = pv.evidence(inp); base = pv.p5_base(inp, f, check_rebuild=True)
    rf = ridge_fields(inp["q"], inp["valid"], sigma=p3.SIGMA, int_sigma=p3.INT_SIGMA, n_dir=p3.N_DIR)
    f["coh"] = np.asarray(rf["coh"], np.float32); return inp, f, base

def additions(inp, f, base, cont, coh, long_px, ext_px, coh_mean=None):
    far = inp["far"]; coh_mean = coh if coh_mean is None else coh_mean
    inner = ndimage.distance_transform_edt(np.pad(inp["valid"], 1))[1:-1, 1:-1] > EDGE_PX  # drop footprint-edge q artefacts
    cand = f["crest"] & far & inner & (f["E"] >= cont) & (f["coh"] >= coh) & ~base
    cand &= ndimage.distance_transform_edt(~base) > 2  # no duplicate lines beside straightened P5
    sk = np.asarray(skeletonize(cand), bool) & far & ~base
    lab, n = ndimage.label(sk, structure=S8)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    touch = np.zeros(n + 1, bool); touch[np.unique(lab[ndimage.binary_dilation(base, S8, iterations=3) & sk])] = True
    mc = ndimage.mean(f["coh"], lab, index=np.arange(n + 1))
    keep = ((touch & (sizes >= ext_px)) | (sizes >= long_px)) & (np.nan_to_num(mc) >= coh_mean); keep[0] = False
    add_sk = keep[lab] & sk
    recs = dq.straighten_skeleton(add_sk, inp["T"])
    add = dq.render_lines([r["geom"] for r in recs], sk.shape, inp["T"]) & inner & far & ~inp["reno"] & ~base
    return add, recs, {"components": int(keep.sum()), "ext_components": int((keep & touch).sum()), "standalone": int((keep & ~touch).sum())}

if __name__ == "__main__":
    inp, f, base = setup(); nb = int(base.sum())
    if sys.argv[1] == "sweep":
        for cont in (-1.0, -1.5, -2.0):
            for coh in (0.4, 0.5):
                for lp in (25,):
                    a, r, c = additions(inp, f, base, cont, coh, lp, 8)
                    print(cont, coh, lp, int(a.sum()), round(a.sum() / nb * 100, 1), "%", "q_med", round(float(np.median(inp["q"][a])), 3) if a.any() else None, c, flush=True)
    else:
        cont, coh, lp, ep = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        a, recs, c = additions(inp, f, base, cont, coh, lp, ep)
        pred = (base | a) & inp["valid"] & ~inp["reno"]
        dq.write_map(OUT, pred, inp["valid"], inp["profile"])
        import build_p5_variants as bv
        g, tiles, n = bv.gates(OUT, inp)
        dig = hashlib.sha256(OUT.read_bytes()).hexdigest(); Path(str(OUT) + ".sha256").write_text(f"{dig}  {OUT.name}\n")
        dk = inp["dk"][a]; bands = {k: int(((dk > lo) & (dk <= hi)).sum()) for k, lo, hi in (("10-20px", 10, 20), ("20-50px", 20, 50), ("50-100px", 50, 100), (">100px", 100, 1e9))}
        dp5 = ndimage.distance_transform_edt(~base)[a]
        np.save("/workspace/candidates/p5_aggr/added_mask.npy", a)
        side = {"file": str(OUT), "sha256": dig, "positives": n, "p5_px": nb, "added_px": int(a.sum()), "pct_added": round(a.sum() / nb * 100, 1),
                "all_p5_kept": bool((pred & base).sum() == nb), "params": {"E_cont": cont, "coh_min": coh, "long_px": lp, "ext_px": ep},
                "comp": c, "added_km": round(sum(r["length_m"] for r in recs) / 1000, 1), "added_known_fault_bands": bands,
                "added_dist_to_P5": {"adjacent<=2px": int((dp5 <= 2).sum()), "3-10px": int(((dp5 > 2) & (dp5 <= 10)).sum()), ">10px": int((dp5 > 10).sum())},
                "median_q_added": float(np.median(inp["q"][a])), "median_q_p5": float(np.median(inp["q"][base])),
                "gates": g, "all_gates_pass": all(g.values()), "uses_human_traces": False, "basin_mask": False}
        Path(str(OUT) + ".json").write_text(json.dumps(side, indent=1)); print(json.dumps(side, indent=1))
