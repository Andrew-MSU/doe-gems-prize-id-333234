"""P5 E-ctx-dem: P4 + frozen DEM slope-break evidence (SPEC_UNCAPPED.md, P5, reviewer resume #8).

Never reads Andrew's traces. No pixel caps. Run once.
"""
from __future__ import annotations

import hashlib, json, math, sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import derive_traces_q as dq  # noqa: E402
import derive_uncapped_p3 as p3  # noqa: E402
import derive_uncapped_p4 as p4  # noqa: E402
import trace_agreement as ta  # noqa: E402
import u6_handtraces_probe as probe  # noqa: E402
from decode.trace import ridge_fields  # noqa: E402

DEM_PATH = Path("/workspace/dem/derived/dem3dep_100m_features.tif")
DEM_SHA = "acf15dea4228ee7e1520e063788518133a1bfa0e74803af74bd9f3e91837ea3f"
DEM_EDGES = [0.011122, 0.071483, 0.151014, 0.235278, 0.327312, 0.424388, 0.532778, 0.648078, 0.764168, 0.879957, 0.999932]
LLR_DEM = [-0.6530, -0.6530, -0.4488, -0.0734, 0.1225, 0.1225, 0.1225, 0.1225, 0.1225, 0.1225]
DEM_TABLE_SHA = "2cf403771fa03e663254290dfce29ffee3c9fbdeaf6bc1121cdfbe062642d2f0"
LN3 = math.log(3.0)


def dem_table_sha(edges=DEM_EDGES, llr=LLR_DEM):
    return hashlib.sha256(np.asarray(list(edges) + list(llr), np.float64).tobytes()).hexdigest()


def dem_evidence(sb, llr=LLR_DEM):
    k = np.clip(np.searchsorted(np.asarray(DEM_EDGES), sb, side="right") - 1, 0, 9)
    d = np.asarray(llr, np.float64)[k]
    return np.where(np.isfinite(sb), d, 0.0)


def ectx_dem_mask(q, valid, far, C, sb, llr=LLR_DEM, min_px=p3.MIN_PX):
    from skimage.morphology import skeletonize

    qs = dq.gaussian_smooth_valid(np.asarray(q, np.float64), valid, p3.SIGMA)
    rf = ridge_fields(q, valid, sigma=p3.SIGMA, int_sigma=p3.INT_SIGMA, n_dir=p3.N_DIR)
    crest = np.asarray(rf["crest"], bool)
    ctx = p4.context(np.asarray(rf["theta"], np.float64), C)
    dem = dem_evidence(sb, llr)
    E = p4.llr_q(qs) + ctx + dem
    low = crest & far & (E >= 0)
    lab, _ = ndimage.label(low, structure=np.ones((3, 3), bool))
    seeded = np.unique(lab[low & (E >= LN3)])
    seeded = seeded[seeded > 0]
    hyst = np.isin(lab, seeded) & low
    sk = np.asarray(skeletonize(hyst), bool) & far
    lab2, _ = ndimage.label(sk, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab2.ravel())
    keep = sizes >= int(min_px)
    keep[0] = False
    out = keep[lab2] & sk
    df = dem[crest & far]
    return out, {"crest_px": int(crest.sum()), "low_px": int(low.sum()), "seeded_components": int(seeded.size),
                 "hyst_px": int(hyst.sum()), "checkpoint_px": int(out.sum()), "checkpoint_components": int(keep.sum()),
                 "dem_far_crest": {"mean": float(df.mean()), "share_lt0": float((df < 0).mean()),
                                   "share_gt0": float((df > 0).mean())}}


def main():
    import rasterio

    assert p3.table_sha() == p3.TABLE_SHA
    assert dem_table_sha() == DEM_TABLE_SHA, dem_table_sha()
    assert dq.h.sha256_file(DEM_PATH) == DEM_SHA
    q_path = Path("/workspace/candidates/U6_u4t_favorability_q_unmasked.tif")
    assert dq.h.sha256_file(q_path) == dq.Q_UNMASKED_SHA256
    q, _qv, _qp, _qt = dq.load_q(q_path)
    _u6, footprint, profile, T = ta.load_binary_raster(Path(dq.U6_DOTS_DEFAULT))
    valid = np.asarray(footprint, bool)
    fault = ta.load_fault_mask(Path(dq.FAULTS_DEFAULT), q.shape, T)
    reno = probe.reno_mask(q.shape, T)
    far = valid & (ndimage.distance_transform_edt(~fault) > p3.EXCL_PX) & ~reno
    with rasterio.open(p4.C12_PATH) as s:
        C = s.read().astype(np.float32)
    with rasterio.open(DEM_PATH) as s:
        assert s.shape == q.shape and tuple(s.transform)[:6] == tuple(T)[:6]
        sb = s.read(list(s.descriptions).index("sb_rank") + 1).astype(np.float64)
    print("dem NaN on far:", int((~np.isfinite(sb) & far).sum()), flush=True)
    # self-check: LLR_DEM == 0 reproduces P4's checkpoint exactly
    sk0, c0 = ectx_dem_mask(q, valid, far, C, sb, llr=[0.0] * 10)
    print("self-check (dem=0)", c0["checkpoint_px"], c0["checkpoint_components"], flush=True)
    assert (c0["checkpoint_px"], c0["checkpoint_components"]) == (28974, 1126)
    sk, counts = ectx_dem_mask(q, valid, far, C, sb)
    counts["vs_p4"] = {"shared": int((sk & sk0).sum()), "only_p4": int((sk0 & ~sk).sum()), "only_p5": int((sk & ~sk0).sum())}
    print("checkpoint", json.dumps(counts), flush=True)
    del sk0
    recs = dq.straighten_skeleton(sk, T)
    pred = dq.render_lines([r["geom"] for r in recs], q.shape, T) & valid & far & ~reno
    out = Path("/workspace/candidates/derived/u4d_ectx_dem_uncapped_raw.tif")
    digest = dq._write_derived_tif(out, pred, valid, profile)
    L = np.array([r["length_m"] for r in recs]) / 1000.0
    nv = sum(r["n_vertices"] for r in recs)
    gj = {"type": "FeatureCollection", "crs": "EPSG:32611", "features": [
        {"type": "Feature", "properties": {"length_m": r["length_m"], "strike_deg": r["strike_deg"]},
         "geometry": {"type": "LineString", "coordinates": [list(c) for c in r["geom"].coords]}} for r in recs]}
    Path("/workspace/candidates/derived/u4d_ectx_dem_uncapped_lines.geojson").write_text(json.dumps(gj))
    side = {"name": "u4d_ectx_dem_uncapped_v1", "uses_human_traces": False, "select": False, "upload": False,
            "spec": "docs/experiments/2026-10-09-uncapped/SPEC_UNCAPPED.md P5",
            "table_sha": p3.TABLE_SHA, "dem_table": {"edges": DEM_EDGES, "llr": LLR_DEM, "sha": DEM_TABLE_SHA},
            "sha256_dem": DEM_SHA, "dem_band": "sb_rank",
            "sha256_c12": hashlib.sha256(p4.C12_PATH.read_bytes()).hexdigest(),
            "seed": "E>=ln3", "continue": "E>=0", "min_px": p3.MIN_PX,
            "sha256_q_unmasked": dq.Q_UNMASKED_SHA256, "sha256_faults": dq.h.sha256_file(Path(dq.FAULTS_DEFAULT)),
            "self_check_dem0": c0 | {}, "checkpoint": counts, "n_lines": len(recs), "n_px": int(pred.sum()),
            "total_km": float(L.sum()), "median_km": float(np.median(L)), "vertices_per_km": float(nv / L.sum()),
            "median_q": float(np.median(q[pred])), "sha256_raw": digest}
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n")
    print(json.dumps({k: v for k, v in side.items() if k != "self_check_dem0"}, indent=1))


if __name__ == "__main__":
    main()
