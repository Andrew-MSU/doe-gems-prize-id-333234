"""Deterministic per-strand feature tables, 5-fold 25-km block-CV `coded_trace_score` LightGBM,
and 13-subset least-squares logistic strand-rate calibration (`strand_rates_from_scores --coded-traces`).
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

from gems_repro.config import DataPaths
from gems_repro.io_utils import read_mask

warnings.filterwarnings("ignore")

RATE3_TABLE = {
    (0, 0, 0): 0.062, (0, 0, 1): 0.121, (0, 1, 0): 0.139, (0, 1, 1): 0.251,
    (1, 0, 0): 0.133, (1, 0, 1): 0.242, (1, 1, 0): 0.272, (1, 1, 1): 0.438,
}
CODED_GBM_FEATURES = [
    "strong", "model", "ref", "crest", "cov_model", "cov_ref", "cov_crest",
    "level", "closef", "lidar_cov", "model_opinions", "scarp", "scarp_hi",
    "dk_min", "dk_mean", "dk_share20", "flat_share", "dflat_mean", "length_px",
]
MEASURED_SUBSETS = [
    ("all", "01_all_v97a.tif", 0.2997),
    ("strong", "02_strong.tif", 0.2570),
    ("hand_like_top", "03_hand_like_top.tif", 0.1833),
    ("model", "04_model.tif", 0.1508),
    ("nov", "05_nov.tif", 0.2349),
    ("main_survey", "06_main_survey.tif", 0.2368),
    ("accepted", "07_accepted.tif", 0.0617),
    ("strong_and_nov", "08_strong_and_nov.tif", 0.1902),
    ("four_or_five", "09_four_or_five.tif", 0.1599),
    ("review_confirmed_low", "10_review_confirmed_low.tif", 0.0842),
    ("reader_blind_line", "11_reader_blind_line.tif", 0.0496),
    ("range_interior", "12_range_interior.tif", 0.0936),
    ("lidar_line", "13_lidar_line.tif", 0.1692),
]
HAND_SUBSETS = {"nov", "accepted", "strong_and_nov", "four_or_five"}


def build_strand_flags(
    v97a_strands: list[dict],
    scan_cov_df: pd.DataFrame,
    hand_df: pd.DataFrame,
    crest_lines: np.ndarray,
    ours3_lines: np.ndarray,
    ref_e12_lines: np.ndarray,
    scarpnet_logit: np.ndarray,
    within: float = 3.0,
) -> pd.DataFrame:
    """Reproduce `strand_flags.py` (`v97a_strand_flags.csv`) directly in memory."""
    dc = ndi.distance_transform_edt(~crest_lines)
    dm = ndi.distance_transform_edt(~ours3_lines)
    dref = ndi.distance_transform_edt(~ref_e12_lines)
    sc_ok = np.isfinite(scarpnet_logit)
    sc_near = ndi.maximum_filter(np.nan_to_num(scarpnet_logit, nan=-20.0), 3)

    N = scan_cov_df.set_index("id")
    T = hand_df.set_index("id")
    rows = []
    for s in v97a_strands:
        r, c = np.asarray(s["rows"]), np.asarray(s["cols"])
        ok = sc_ok[r, c]
        rows.append({
            "id": s["id"],
            "cov_crest": round(float(np.mean(dc[r, c] <= within)), 4),
            "cov_model": round(float(np.mean(dm[r, c] <= within)), 4),
            "cov_ref": round(float(np.mean(dref[r, c] <= within)), 4),
            "scarp": round(float(sc_near[r, c][ok].mean()), 4) if ok.mean() >= 0.5 else np.nan,
        })
    V = pd.DataFrame(rows).set_index("id").join(N[["n_px", "tier", "cov_nov", "cov_nov23"]]).join(T[["hand"]])
    V["strong"] = (V.tier == "agree").astype(int)
    V["oct"] = (V.hand == 1).astype(int)
    V["nov"] = (V.cov_nov >= 0.5).astype(int)
    V["crest"] = (V.cov_crest >= 0.5).astype(int)
    V["model"] = (V.cov_model >= 0.5).astype(int)
    V["conf_count"] = V[["strong", "oct", "nov", "crest", "model"]].sum(axis=1)
    V["ref"] = (V.cov_ref >= 0.5).astype(int)

    S = V[V.scarp.notna()].sort_values("scarp", ascending=False)
    w = S.n_px.to_numpy(float)
    V["scarp_hi"] = 0
    V.loc[S.index[(np.cumsum(w) - w) < w.sum() / 3.0], "scarp_hi"] = 1
    V["model_opinions"] = V.model + V.ref + V.scarp_hi
    cols = [
        "n_px", "tier", "hand", "cov_nov", "cov_nov23", "cov_crest", "cov_model",
        "strong", "oct", "nov", "crest", "model", "conf_count",
        "cov_ref", "ref", "scarp", "scarp_hi", "model_opinions",
    ]
    return V[cols].reset_index()


def build_strand_geometry(
    v97a_strands: list[dict],
    flags_df: pd.DataFrame,
    known_tif,
    flat_raw_class: np.ndarray,
) -> pd.DataFrame:
    """Reproduce `strand_geometry.py` (`v97a_strand_geometry.csv`)."""
    with rasterio.open(known_tif) as s:
        ef, tr = s.read(1), s.transform
    dk = ndi.distance_transform_edt(ef != 1)
    dflat = ndi.distance_transform_edt(~flat_raw_class)
    fl = flags_df.set_index("id")
    rows = []
    for s in v97a_strands:
        rr, cc = np.asarray(s["rows"]), np.asarray(s["cols"])
        d = dk[rr, cc]
        pr, pc = rr - rr.mean(), cc - cc.mean()
        if rr.size >= 3:
            _, v = np.linalg.eigh(np.array([[np.mean(pr * pr), np.mean(pr * pc)], [np.mean(pr * pc), np.mean(pc * pc)]]))
            t = pr * v[0, 1] + pc * v[1, 1]
            length = float(t.max() - t.min()) + 1.0
        else:
            length = float(rr.size)
        f = fl.loc[s["id"]]
        x, y = tr * (cc.mean() + 0.5, rr.mean() + 0.5)
        rows.append({
            "id": s["id"],
            "n_px": int(rr.size),
            "row_c": round(float(rr.mean()), 1),
            "col_c": round(float(cc.mean()), 1),
            "x_c": round(x),
            "y_c": round(y),
            "dk_min": round(float(d.min()), 1),
            "dk_mean": round(float(d.mean()), 1),
            "dk_share20": round(float(np.mean(d <= 20)), 3),
            "flat_share": round(float(flat_raw_class[rr, cc].mean()), 3),
            "dflat_mean": round(float(dflat[rr, cc].mean()), 1),
            "length_px": round(length, 1),
            "strong": int(f.strong),
            "model": int(f.model),
            "nov": int(f.nov),
            "rate3": RATE3_TABLE[(int(f.strong), int(f.model), int(f.nov))],
        })
    return pd.DataFrame(rows)


def build_model_opinions_pc(
    v97a_strands: list[dict],
    tiers_df: pd.DataFrame,
    ours3_lines: np.ndarray,
    pc27_lines: np.ndarray,
    within: float = 3.0,
) -> pd.DataFrame:
    """Reproduce `model_opinions.py` (`v97a_model_opinions_pc.csv`)."""
    d_ours3 = ndi.distance_transform_edt(~ours3_lines)
    d_pc27 = ndi.distance_transform_edt(~pc27_lines)
    tiers = tiers_df.set_index("id")["grp"]
    rows = []
    for s in v97a_strands:
        r, c = np.asarray(s["rows"]), np.asarray(s["cols"])
        c_o = round(float(np.mean(d_ours3[r, c] <= within)), 4)
        c_p = round(float(np.mean(d_pc27[r, c] <= within)), 4)
        rows.append({
            "id": s["id"],
            "n_px": len(r),
            "tier": tiers[s["id"]],
            "cov_ours3": c_o,
            "cov_pc_all_27runs": c_p,
            "ours3": int(c_o >= 0.5),
            "pc_all_27runs": int(c_p >= 0.5),
            "n_models": int(c_o >= 0.5) + int(c_p >= 0.5),
        })
    return pd.DataFrame(rows)


def fit_coded_trace_score_and_rates(
    paths: DataPaths,
    v97a_strands: list[dict],
    flags_df: pd.DataFrame,
    geo_df: pd.DataFrame,
    scan_cov_df: pd.DataFrame,
    lidar_cov_bool: np.ndarray,
    l4_levels: list[np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run deterministic 5-fold 25-km block-CV LightGBM (`coded_trace_score.py`) and 13-subset
    least-squares logistic calibration (`strand_rates_from_scores.py --coded-traces`).
    """
    pool_map = {s["id"]: s for s in v97a_strands}
    H, W = lidar_cov_bool.shape
    dms = [ndi.distance_transform_edt(~m) for m in l4_levels]

    T = (
        flags_df[["id", "n_px", "strong", "crest", "model", "ref", "cov_crest", "cov_model", "cov_ref", "scarp", "scarp_hi", "model_opinions"]]
        .merge(geo_df[["id", "x_c", "y_c", "dk_min", "dk_mean", "dk_share20", "flat_share", "dflat_mean", "length_px"]], on="id")
        .merge(scan_cov_df[["id", "cov_nov", "cov_nov23"]], on="id")
    )

    lev, clo, lid = [], [], []
    for sid in T.id.tolist():
        rr, cc = np.asarray(pool_map[sid]["rows"]), np.asarray(pool_map[sid]["cols"])
        lid.append(float(lidar_cov_bool[rr, cc].mean()))
        first, close = len(l4_levels), np.nan
        for li, dm in enumerate(dms):
            if float((dm[rr, cc] <= 3.0).mean()) >= 0.5:
                first = li
                r0, r1, c0, c1 = max(rr.min() - 6, 0), min(rr.max() + 7, H), max(cc.min() - 6, 0), min(cc.max() + 7, W)
                cellm = np.zeros((r1 - r0, c1 - c0), bool)
                cellm[rr - r0, cc - c0] = True
                dk_loc = ndi.distance_transform_edt(~cellm)
                b = l4_levels[li][r0:r1, c0:c1] & (dk_loc <= 3.0)
                close = float((dk_loc[b] < 1.5).mean()) if b.any() else 0.0
                break
        lev.append(first)
        clo.append(close)

    T["level"], T["close"], T["lidar_cov"] = lev, clo, lid
    T["closef"] = T["close"].fillna(0.0)
    groups = (T.x_c // 25000).astype(int) * 1000 + (T.y_c // 25000).astype(int)
    X_gbm = T[CODED_GBM_FEATURES].astype(float)

    for target, col in (("cov_nov", "p_traced"), ("cov_nov23", "p_traced23")):
        y = (T[target] >= 0.5).astype(int).values
        p = np.zeros(len(T))
        for tr_i, te_i in GroupKFold(5).split(X_gbm, y, groups):
            clf = lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                colsample_bytree=0.8, random_state=0, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1,
            )
            clf.fit(X_gbm.iloc[tr_i], y[tr_i])
            p[te_i] = clf.predict_proba(X_gbm.iloc[te_i])[:, 1]
        T[col] = p

    coded_df = T[["id", "n_px", "level", "close", "lidar_cov", "p_traced", "p_traced23"]].copy()

    # 13-subset least-squares logistic calibration (no strand rate reads any human subset membership!)
    n_arr = np.array([len(s["rows"]) for s in v97a_strands], dtype=float)
    cols_m, hits_m, labels_m = [], [], []
    for label, fname, score in MEASURED_SUBSETS:
        mk = read_mask(paths.measured_subsets_dir / fname)
        mem = np.array([mk[s["rows"], s["cols"]].mean() for s in v97a_strands])
        cols_m.append(mem)
        hits_m.append(score * (9686.4 + 0.2 * int(mk.sum())))
        labels_m.append(label)

    X_mat = np.column_stack(cols_m)
    H_vec = np.array(hits_m, dtype=float)
    lg_fn = lambda q: np.log(np.clip(q, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(q, 1e-4, 1.0 - 1e-4)))
    code_labels = [l for l in labels_m if l not in HAND_SUBSETS]
    coded_idx = coded_df.set_index("id").loc[[s["id"] for s in v97a_strands]]
    Phi = np.column_stack([X_mat[:, labels_m.index(l)] for l in code_labels] + [lg_fn(coded_idx["p_traced"].values)])

    def res_fn(lam):
        p = 1.0 / (1.0 + np.exp(-(Phi @ lam)))
        return (X_mat.T @ (n_arr * p) - H_vec) / np.sqrt(H_vec)

    lam0 = np.zeros(Phi.shape[1])
    lam0[0] = np.log(H_vec[0] / n_arr.sum() / (1.0 - H_vec[0] / n_arr.sum()))
    sol = least_squares(res_fn, lam0, method="lm", max_nfev=4000)
    rates = 1.0 / (1.0 + np.exp(-(Phi @ sol.x)))

    out_rates = pd.DataFrame({"id": [s["id"] for s in v97a_strands], "n_px": n_arr.astype(int), "rate": rates})
    for cl in code_labels[1:]:
        out_rates[cl] = (X_mat[:, labels_m.index(cl)] > 0.5).astype(int)
    out_rates["p_traced"] = coded_idx["p_traced"].values
    out_rates["p_traced23"] = coded_idx["p_traced23"].values
    return coded_df, out_rates
