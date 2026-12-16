"""Deterministic end-to-end assembly for Selected Submission `id-333234` (22,321 px).

Runs every algorithmic stage in memory from raw competition rasters, raw external vectors,
multi-scale terrain fields, proposal strand tables, and out-of-fold neural logit arrays,
writing `submission_id333234_newonly.tif` (`sha256: 2eb5c9fc58c62c4d9acfe7219007cd8bc2edcdc05f75f8e1ebe6b39a2d42a5a0`).
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from gems_repro.assembly.despur import prune_perp_spurs
from gems_repro.assembly.verify import verify_submission_geotiff
from gems_repro.calibration import trace_geometry as TG
from gems_repro.calibration import trace_terrain as TT
from gems_repro.calibration.code_only_chain import build_chain_to_203_and_210_diffs
from gems_repro.calibration.strand_tables import (
    build_model_opinions_pc,
    build_strand_flags,
    build_strand_geometry,
    fit_coded_trace_score_and_rates,
)
from gems_repro.config import DataPaths
from gems_repro.features.geomorphic_masks import compute_flat_and_interior_masks, compute_incised_trench_mask
from gems_repro.features.lidar_20m import lidar_coverage_100m
from gems_repro.features.rasterize_vectors import rasterize_ds249_gpkg_100m, rasterize_vector_lines_100m
from gems_repro.io_utils import read_known, read_mask, write_newonly
from gems_repro.models.ridge_drawer import draw_ridges, extract_model_lines
from gems_repro.proposals.strand_pool import centre_line, dash_tier_map


def _clean_band(arr: np.ndarray) -> np.ndarray:
    ok = np.isfinite(arr) & (np.abs(arr) < 1e10) & (arr > -900.0)
    return np.where(ok, arr, 0.0).astype(np.float32)


def _dash_chain_coords(rr: np.ndarray, cc: np.ndarray, step: int, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    if rr.size:
        keep = slice(step // 2, None, step)
        out[rr[keep], cc[keep]] = True
    return out


def build_known_strike_3km(known: np.ndarray) -> np.ndarray:
    """Circular axial mean strike (degrees E of N in [0, 180)) of known faults within 3 km (30 px)."""
    rr_k, cc_k = np.nonzero(known)
    pts_k = np.column_stack([rr_k.astype(np.float64), cc_k.astype(np.float64)])
    tree_k = cKDTree(pts_k)
    nbrs_k = tree_k.query_ball_point(pts_k, r=6.0)
    az_k = np.zeros(len(rr_k), dtype=np.float64)
    for i, idx in enumerate(nbrs_k):
        if len(idx) >= 2:
            sub = pts_k[idx]
            y = -sub[:, 0] + sub[:, 0].mean()
            x = sub[:, 1] - sub[:, 1].mean()
            tx = 0.5 * np.arctan2(2.0 * np.mean(x * y), np.mean(x * x) - np.mean(y * y))
            az_k[i] = np.degrees(np.arctan2(np.cos(tx), np.sin(tx))) % 180.0
    az_k_map = np.zeros(known.shape, dtype=np.float64)
    az_k_map[rr_k, cc_k] = az_k
    _, (kr, kc) = ndi.distance_transform_edt(~known, return_indices=True)
    near_az = az_k_map[kr, kc]
    yy, xx = np.ogrid[-30:31, -30:31]
    disk30 = ((xx * xx + yy * yy) <= 900).astype(np.float64)
    cnt30 = fftconvolve(known.astype(np.float64), disk30, mode="same")
    c2 = fftconvolve(np.where(known, np.cos(np.radians(2.0 * az_k_map)), 0.0), disk30, mode="same")
    s2 = fftconvolve(np.where(known, np.sin(np.radians(2.0 * az_k_map)), 0.0), disk30, mode="same")
    return np.where(cnt30 > 0.5, (0.5 * np.degrees(np.arctan2(s2, c2))) % 180.0, near_az)


def split_skeleton_into_1d_chains(mask: np.ndarray, min_len: int = 6) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Skeletonize `mask`, cut all junctions (`8-deg >= 3`), reject closed rings, and return ordered 1D pixel chains."""
    skel = skeletonize(mask)
    nb_k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nb = ndi.convolve(skel.astype(np.uint8), nb_k, mode="constant")
    pure = skel & (nb <= 2)
    nb_p = ndi.convolve(pure.astype(np.uint8), nb_k, mode="constant")
    lab, _ = ndi.label(pure, np.ones((3, 3), dtype=bool))

    chains: list[tuple[np.ndarray, np.ndarray]] = []
    closed_rings = 0
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        sub = lab[sl] == k
        if int(sub.sum()) < min_len:
            continue
        r0_off, c0_off = sl[0].start, sl[1].start
        rr_loc, cc_loc = np.nonzero(sub)
        rr_all, cc_all = rr_loc + r0_off, cc_loc + c0_off
        ends = np.argwhere(nb_p[rr_all, cc_all] == 1).ravel()
        if ends.size < 2:
            closed_rings += 1
            continue
        sr, sc = sorted((int(rr_all[i]), int(cc_all[i])) for i in ends)[0]

        visited = np.zeros_like(sub)
        ord_r, ord_c = [sr], [sc]
        visited[sr - r0_off, sc - c0_off] = True
        cr, cc_cur = sr, sc
        while True:
            nxt = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and sl[0].start <= cr + dr < sl[0].stop and sl[1].start <= cc_cur + dc < sl[1].stop:
                        lr, lc = cr + dr - r0_off, cc_cur + dc - c0_off
                        if sub[lr, lc] and not visited[lr, lc]:
                            nxt.append((abs(dr) + abs(dc), cr + dr, cc_cur + dc))
            if not nxt:
                break
            nxt.sort()
            _, cr, cc_cur = nxt[0]
            visited[cr - r0_off, cc_cur - c0_off] = True
            ord_r.append(cr)
            ord_c.append(cc_cur)

        if len(ord_r) >= min_len:
            chains.append((np.asarray(ord_r, dtype=np.int32), np.asarray(ord_c, dtype=np.int32)))

    return chains, closed_rings


def filter_clean_chains(
    cand_mask: np.ndarray,
    base_map: np.ndarray,
    tr,
    dk: np.ndarray,
    d_flat: np.ndarray,
    az_known: np.ndarray,
    p_off4_m: np.ndarray,
    p_l4_m: np.ndarray,
    p_pu_m: np.ndarray,
    s1m_med: np.ndarray,
    confirm_ov: np.ndarray,
    *,
    min_len: int = 7,
    lidar_edge: bool = True,
    allow_piedmont_splay: bool = False,
    min_straight_belt: float = 0.83,
    min_straight_interior: float = 0.88,
    allow_interior: bool = True,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Filter candidate ridge mask into linear, geology-verified 1D fault chains."""
    d_base, (br_idx, bc_idx) = ndi.distance_transform_edt(~base_map, return_indices=True)
    work = cand_mask & (d_base > 3.0)
    raw_chains, n_rings = split_skeleton_into_1d_chains(work, min_len=min_len)

    kept_chains: list[tuple[np.ndarray, np.ndarray]] = []
    stats = {"raw_1d_chains": len(raw_chains), "closed_rings_killed": n_rings, "kept": 0}

    for rr, cc in raw_chains:
        pts_full = [[tr.c + (int(c) + 0.5) * tr.a, tr.f + (int(r) + 0.5) * tr.e] for r, c in zip(rr, cc)]
        k0, k1 = TG.tip_trim(pts_full, max_turn=60.0)
        rr, cc, pts = rr[k0:k1 + 1], cc[k0:k1 + 1], pts_full[k0:k1 + 1]
        if len(pts) >= 4:
            b0, b1 = TG.bend_trim(pts, max_bend=85.0)
            rr, cc, pts = rr[b0:b1 + 1], cc[b0:b1 + 1], pts[b0:b1 + 1]
        if rr.size < min_len:
            continue

        db_vals = d_base[rr, cc]
        if not lidar_edge:
            if float((db_vals <= 11.0).mean()) >= 0.35 or float(db_vals.min()) < 6.0:
                continue
        else:
            if float((db_vals <= 9.5).mean()) >= 0.55:
                if not allow_piedmont_splay:
                    continue
                min_db = float(db_vals.min())
                df_chain = float(d_flat[rr, cc].mean())
                df_trunk = float(d_flat[br_idx[rr, cc], bc_idx[rr, cc]].mean())
                piedmont_ok = (
                    min_db >= 4.5
                    and df_chain <= (df_trunk - 1.2)
                    and float(p_off4_m[rr, cc].mean()) >= 0.50
                    and (float(p_l4_m[rr, cc].mean()) >= 0.44 or float(p_pu_m[rr, cc].mean()) >= 0.54)
                    and float(s1m_med[rr, cc].mean()) >= 0.35
                )
                if not piedmont_ok:
                    continue

        mean_dflat = float(d_flat[rr, cc].mean())
        is_interior = mean_dflat > 15.0
        if is_interior and not allow_interior:
            continue

        gm = TG.measures(pts)
        req_straight = min_straight_interior if is_interior else min_straight_belt
        if gm["straight"] < req_straight or gm["reversal"] > 60.0 or TG.circles_back(gm):
            continue
        if TG.runs_along_edge(TG.along_edge(pts), lidar_line=lidar_edge):
            continue

        tf = TT.features(pts)
        if TT.follows({"valley": tf["valley"], "ridge": tf["ridge"]}) or TT.follows_stream(tf):
            continue
        if TT.on_mountain_crest(TT.mountain_crest(pts)):
            continue
        if lidar_edge and TT.on_wash_bank(TT.wash_bank(pts)):
            continue

        if is_interior:
            if (np.isfinite(tf["contour"]) and tf["contour"] > 0.55) or (np.isfinite(tf["one_sided"]) and tf["one_sided"] < 0.35):
                continue
            if mean_dflat > 18.0 and float(confirm_ov[rr, cc].mean()) < 0.35:
                continue

        if float(dk[rr, cc].mean()) <= 25.0 and float(confirm_ov[rr, cc].mean()) < 0.40:
            y = -rr.astype(np.float64)
            x = cc.astype(np.float64)
            y -= y.mean()
            x -= x.mean()
            tx = 0.5 * np.arctan2(2.0 * np.mean(x * y), np.mean(x * x) - np.mean(y * y))
            paz = float(np.degrees(np.arctan2(np.cos(tx), np.sin(tx))) % 180.0)
            dt = np.abs(paz - az_known[rr, cc]) % 180.0
            if float(np.minimum(dt, 180.0 - dt).mean()) > 45.0:
                continue

        kept_chains.append((rr, cc))
        stats["kept"] += 1

    return kept_chains, stats


def place_weak_sets_l8(
    base_map: np.ndarray,
    protected_pub: np.ndarray,
    allowed_offflat: np.ndarray,
    ml_weak: np.ndarray,
    segs: list[dict],
    cells_npz,
) -> np.ndarray:
    """8-seed 20 m lidar (`L8`) scarp-toe placement of the 5 non-v9.7a line sets (`hs, lp, cr, ml, ex`)."""
    dML = ndi.distance_transform_edt(~ml_weak)
    H, W = base_map.shape
    rem_2a = np.zeros_like(base_map)
    add_2a = np.zeros_like(base_map)
    for k, s in enumerate(segs):
        if s["src"] not in ("hs", "lp", "cr", "ml", "ex"):
            continue
        rr = cells_npz["rows"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        cc = cells_npz["cols"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        if rr.size == 0 or float((dML[rr, cc] <= 3.0).mean()) < 0.5:
            continue
        r0, r1, c0, c1 = max(rr.min() - 6, 0), min(rr.max() + 7, H), max(cc.min() - 6, 0), min(cc.max() + 7, W)
        sl = (slice(r0, r1), slice(c0, c1))
        cellm = np.zeros((r1 - r0, c1 - c0), dtype=bool)
        cellm[rr - r0, cc - c0] = True
        mine = base_map[sl] & cellm & ~protected_pub[sl]
        if not mine.any():
            continue
        live = ndi.binary_dilation(mine, np.ones((3, 3), dtype=bool)) & cellm
        rep = live & (dML[sl] <= 3.0)
        if not rep.any():
            continue
        dk_loc, (jr, jc) = ndi.distance_transform_edt(~cellm, return_indices=True)
        cand_l = ml_weak[sl] & (dk_loc <= 3.0) & live[jr, jc] & allowed_offflat[sl]
        if not cand_l.any():
            continue
        rem_2a[sl] |= (mine & rep)
        add_2a[sl] |= dash_tier_map(cand_l, 3)
    return ((base_map & ~rem_2a) | add_2a) | protected_pub


def clean_interior_loops_in_191(
    base_191: np.ndarray,
    m188: np.ndarray,
    d_flat: np.ndarray,
    p_off4_m: np.ndarray,
    have_lidar: np.ndarray,
    own_s: np.ndarray,
) -> np.ndarray:
    """Scrub `Loff4 < 0.25` incised fan-wash flier dashes and range-interior closed/horseshoe mesa loops."""
    flier_191 = (base_191 & ~m188) & (own_s == 0)
    wash_flier_drop = flier_191 & have_lidar & (p_off4_m < 0.25)

    cur = base_191 & ~wash_flier_drop
    lab, _ = ndi.label(cur, np.ones((3, 3), dtype=bool))
    loop_drop = np.zeros_like(cur)
    nb_k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        sub = lab[sl] == k
        if int(sub.sum()) < 10:
            continue
        rr_l, cc_l = np.nonzero(sub)
        rr, cc = rr_l + sl[0].start, cc_l + sl[1].start
        if float(d_flat[rr, cc].mean()) <= 14.0 or float(p_off4_m[rr, cc].mean()) >= 0.42:
            continue
        sk = skeletonize(sub)
        nb = ndi.convolve(sk.astype(np.uint8), nb_k, mode="constant")
        ends = int((sk & (nb == 1)).sum())
        path = centre_line(rr.tolist(), cc.tolist()).astype(int)
        arc = float(np.hypot(*np.diff(path.astype(np.float64), axis=0).T).sum())
        chord = float(np.hypot(*(path[-1] - path[0]))) if len(path) >= 2 else 0.0
        if ends == 0 or (arc >= 10.0 and (chord / max(arc, 1e-6)) < 0.58):
            loop_drop[rr, cc] = True
    return cur & ~loop_drop


def load_elev_mean_100m(paths: DataPaths) -> np.ndarray:
    if paths.elev_mean_100m_npz.exists():
        return np.load(paths.elev_mean_100m_npz)["elev_mean"].astype(np.float64)
    with rasterio.open(paths.demlidar_100m_tif) as d:
        return d.read(list(d.descriptions).index("elev_mean") + 1).astype(np.float64)


def run_full_pipeline_id333234(paths: DataPaths, out_tif: Path, *, expect_exact_sha: bool = True) -> dict:
    """Execute the complete deterministic Stage 1->5 pipeline and write + verify `out_tif`."""
    t0 = time.time()
    TG.configure_geometry_paths(paths.existing_faults_tif, paths.elev20_dm_npy)
    TT.configure_terrain_paths(paths.break_10m_tif, paths.elev20_dm_npy)

    print("[1/5] Computing geomorphic masks & rasterizing raw external vectors...", flush=True)
    known, valid, prof, tr = read_known(paths.existing_faults_tif)
    scored = valid & ~known
    dk = ndi.distance_transform_edt(~known)
    flat_mask, interior_mask, flat_raw_class = compute_flat_and_interior_masks(
        paths.existing_faults_tif, paths.geodawn_features_tif
    )
    trench_mask = compute_incised_trench_mask(paths.existing_faults_tif, flat_mask, paths.elev20_dm_npy)
    d_flat = ndi.distance_transform_edt(~flat_mask)
    if paths.lidar_cov_100m_npy.exists():
        raw_lidar_cov = np.load(paths.lidar_cov_100m_npy) > 0.5
    else:
        raw_lidar_cov = lidar_coverage_100m(paths.elev20_dm_npy, known.shape) > 0.5
    lidar_cov = raw_lidar_cov & scored
    az_known = build_known_strike_3km(known)

    nbmg_100m = rasterize_vector_lines_100m(paths.nbmg_quaternary_geojson, paths.existing_faults_tif) & scored
    ds249_100m = rasterize_ds249_gpkg_100m(paths.ds249_older_gpkg, paths.existing_faults_tif) & scored
    d_ds249 = ndi.distance_transform_edt(~ds249_100m)
    near_ds249 = d_ds249 <= 3.0

    print("[2/5] Extracting multi-scale neural ridges & calibrating coded strand rates...", flush=True)
    oof_l4 = np.load(paths.oof_l4_max_npy)
    oof_off4 = np.load(paths.oof_off4_max_npy)
    oof_pc27 = np.load(paths.oof_pc27_npy)
    oof_ref12 = np.load(paths.oof_ref_e12_npy)
    scarpnet_lg = np.load(paths.oof_scarpnet_npy)

    l4_12k, _ = extract_model_lines(oof_l4, known, valid, target_px=12100, dk=dk)
    l4_36k, _ = extract_model_lines(oof_l4, known, valid, target_px=36300, dk=dk)
    l4_040, _ = extract_model_lines(oof_l4, known, valid, level=0.40, dk=dk)
    l4_032, _ = extract_model_lines(oof_l4, known, valid, level=0.32, dk=dk)
    loff_12k, _ = extract_model_lines(oof_off4, known, valid, target_px=12100, dk=dk)
    pc27_12k, _ = extract_model_lines(oof_pc27, known, valid, target_px=12100, dk=dk)
    ref12_12k, _ = extract_model_lines(oof_ref12, known, valid, target_px=12100, dk=dk)
    # Staged proposal layers shipped in the data bundle. This command does not rebuild them.
    ours3_12k = read_mask(paths.base_layers_dir / "known_fault_model_3run_mean_lines.tif") & scored
    crest_lines = read_mask(paths.base_layers_dir / "filtered_surface_crest_lines.tif") & scored
    del oof_ref12

    pool_all = json.loads(paths.pool_strands_json.read_text(encoding="utf-8"))["strands"]
    v97a_strands = [s for s in pool_all if s["source"] == "v97a"]
    scan_cov_df = pd.read_csv(paths.scan_trace_cov_csv, dtype={"id": str})
    hand_df = pd.read_csv(paths.hand_like_csv, dtype={"id": str})
    tiers_df = pd.read_csv(paths.v97a_tiers_csv, dtype={"id": str})

    flags_df = build_strand_flags(v97a_strands, scan_cov_df, hand_df, crest_lines, ours3_12k, ref12_12k, scarpnet_lg)
    geo_df = build_strand_geometry(v97a_strands, flags_df, paths.existing_faults_tif, flat_raw_class)
    op_pc_df = build_model_opinions_pc(v97a_strands, tiers_df, ours3_12k, pc27_12k)
    _, rates_coded_df = fit_coded_trace_score_and_rates(
        paths, v97a_strands, flags_df, geo_df, scan_cov_df, raw_lidar_cov,
        [l4_12k, l4_36k, l4_040, l4_032],
    )
    del scarpnet_lg, ref12_12k
    gc.collect()

    print("[3/5] Running code-only base & multi-tranche scarp-toe placement chain...", flush=True)
    elev_mean_100m = load_elev_mean_100m(paths)
    chain = build_chain_to_203_and_210_diffs(
        paths, known, valid, tr, dk, flat_mask, interior_mask, trench_mask, elev_mean_100m,
        pool_all, v97a_strands, flags_df, rates_coded_df,
        l4_12k, l4_36k, l4_040, l4_032, loff_12k, nbmg_100m,
    )
    del elev_mean_100m, l4_12k, l4_36k, l4_040, l4_032
    gc.collect()

    m188 = chain["m188"]
    m191 = chain["m191"]
    m201 = chain["m201"]
    m202 = chain["m202"]
    come210 = chain["come210"]
    gone210 = chain["gone210"]
    allowed_offflat = scored & ~flat_mask & ~trench_mask & ~chain["crest_rule"] & ~chain["drain_mask"] & ~chain["shape_mask"]
    nbmg_offflat = (m201 & ~m191) & scored

    print("[4/5] Loading 3-seed PU_Sharp + Loff4 + L4 + 1m scarp1m + PC27 ensembles...", flush=True)
    oof_l8 = (0.5 * oof_l4 + 0.5 * oof_off4).astype(np.float32)
    pu_dirs = paths.pu_seed_dirs()
    pu_max_list = [np.load(d / "oof_logit_100m_max.npy").astype(np.float64) for d in pu_dirs]
    pu_mean_list = [np.load(d / "oof_logit_100m_mean.npy").astype(np.float64) for d in pu_dirs]
    oof_pu = (0.65 * np.nanmean(pu_max_list, axis=0) + 0.35 * np.nanmean(pu_mean_list, axis=0)).astype(np.float32)
    del pu_max_list, pu_mean_list

    have_lidar = np.isfinite(oof_off4) & np.isfinite(oof_pu) & valid
    p_l4 = np.where(np.isfinite(oof_l4) & valid, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(oof_l4), -20, 20))), 0.0).astype(np.float32)
    p_off4 = np.where(np.isfinite(oof_off4) & valid, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(oof_off4), -20, 20))), 0.0).astype(np.float32)
    p_l8 = np.where(np.isfinite(oof_l8) & valid, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(oof_l8), -20, 20))), 0.0).astype(np.float32)
    p_pu_raw = np.where(have_lidar, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(oof_pu), -20, 20))), 0.0).astype(np.float32)

    ref_q = scored & ~flat_mask & have_lidar
    qs = np.array([0.50, 0.80, 0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.993, 0.996, 0.998, 0.999, 0.9995, 1.0])
    off_qv = np.quantile(p_off4[ref_q], qs); off_qv[0] = 0.0
    pu_qv = np.quantile(p_pu_raw[ref_q], qs); pu_qv[0] = 0.0
    p_pu = np.where(have_lidar, np.interp(p_pu_raw, pu_qv, off_qv), 0.0).astype(np.float32)
    p_pu_off = (0.55 * p_pu + 0.45 * p_off4).astype(np.float32)

    p_l4_m = ndi.maximum_filter(p_l4, 3)
    p_off4_m = ndi.maximum_filter(p_off4, 3)
    p_pu_m = ndi.maximum_filter(p_pu, 3)
    del oof_l4, oof_off4, oof_l8, oof_pc27, oof_pu, p_pu_raw
    gc.collect()

    with rasterio.open(paths.scarp1m_tif) as s:
        desc = list(s.descriptions)
        s1m_h = _clean_band(s.read(desc.index("scarp_h_p99") + 1).astype(np.float32))
        s1m_brk = _clean_band(s.read(desc.index("brk_b8_p99") + 1).astype(np.float32))
        s1m_coh = _clean_band(s.read(desc.index("coherence") + 1).astype(np.float32))
    s1m_score = (
        np.arcsinh(np.clip(s1m_h, 0.0, 50.0) / 2.0)
        + np.arcsinh(np.clip(s1m_brk, 0.0, 5.0) / 0.25)
        + 1.5 * np.clip(s1m_coh, 0.0, 1.0)
    ).astype(np.float32)
    s1m_q975 = float(np.quantile(s1m_score[ref_q], 0.975))
    s1m_q955 = float(np.quantile(s1m_score[ref_q], 0.955))
    s1m_m = ndi.maximum_filter(s1m_score, 3)
    s1m_hi = (s1m_m >= s1m_q975) & have_lidar
    s1m_med = (s1m_m >= s1m_q955) & have_lidar
    del s1m_h, s1m_brk, s1m_coh, s1m_score, s1m_m
    gc.collect()

    allow10 = scored & (dk > 10.0) & have_lidar
    L8_36k = draw_ridges(p_l8, 0.65 * 0.488, 0.488, allow10, 5)
    L8_040 = draw_ridges(p_l8, 0.62 * 0.400, 0.400, allow10 & allowed_offflat, 6)
    Loff_040 = draw_ridges(p_off4, 0.62 * 0.400, 0.400, allow10 & allowed_offflat, 6)
    PU_T1 = draw_ridges(p_pu_off, 0.62 * 0.580, 0.580, allow10 & allowed_offflat, 6)
    PU_040 = draw_ridges(p_pu_off, 0.62 * 0.400, 0.400, allow10 & allowed_offflat, 6)
    PU_029_belt = draw_ridges(p_pu_off, 0.65 * 0.295, 0.295, allow10 & allowed_offflat & (d_flat <= 16.0), 7)
    del p_l8, p_l4, p_off4, p_pu, p_pu_off
    gc.collect()

    print("[5/5] Assembling purified L8 core -> PU_Sharp+scarp1m discovery -> id-333234...", flush=True)
    near_pc27 = ndi.distance_transform_edt(~pc27_12k) <= 3.0
    pool_fav = np.zeros(known.shape, dtype=bool)
    for s in pool_all:
        if s["source"] not in ("v97a", "lidar"):
            pool_fav[s["rows"], s["cols"]] = True
    near_fav = ndi.distance_transform_edt(~pool_fav) <= 3.0
    confirm_ov = near_pc27 | near_ds249 | near_fav | s1m_hi

    strands_dict = {s["id"]: s for s in v97a_strands}
    rc_idx = rates_coded_df.set_index("id")
    fl_idx = flags_df.set_index("id")
    op_idx = op_pc_df.set_index("id")
    s_ids = list(rc_idx.index)

    lab_s = np.zeros(known.shape, dtype=np.int32)
    for k, sid in enumerate(s_ids, 1):
        lab_s[strands_dict[sid]["rows"], strands_dict[sid]["cols"]] = k
    dist_s, (ir_s, ic_s) = ndi.distance_transform_edt(lab_s == 0, return_indices=True)
    own_s = np.where(dist_s <= 3.0, lab_s[ir_s, ic_s], 0)

    segs = json.loads(paths.segments_bundle_json.read_text(encoding="utf-8"))["segments"]
    Z = np.load(paths.segment_cells_npz)
    other_sets_mask = np.zeros(known.shape, dtype=bool)
    for k, s in enumerate(segs):
        if s["src"] != "st":
            rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
            cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
            ok = (rr >= 0) & (rr < known.shape[0]) & (cc >= 0) & (cc < known.shape[1])
            other_sets_mask[rr[ok], cc[ok]] = True
    other_sets_mask |= (m191 & (own_s == 0))

    # --- Tier A (Slot 2): Purified L8/Loff4 Core ---
    s2_clean191 = clean_interior_loops_in_191(m191 & ~trench_mask, m188, d_flat, p_off4_m, have_lidar, own_s)
    come202, gone202 = (m202 & ~m191), (m191 & ~m202)
    rem_nc, add_nc = np.zeros_like(s2_clean191), np.zeros_like(s2_clean191)
    for k in range(1, len(s_ids) + 1):
        c40, g40 = come202 & (own_s == k), gone202 & (own_s == k)
        if c40.any() and float(p_off4_m[c40].mean()) >= 0.34:
            rem_nc |= g40
            add_nc |= (c40 & allowed_offflat)
            continue
        c32, g32 = come210 & (own_s == k), gone210 & (own_s == k)
        if c32.any() and float(p_off4_m[c32].mean()) >= 0.34:
            rem_nc |= g32
            add_nc |= (c32 & allowed_offflat)
    s2_nc = (s2_clean191 & ~rem_nc) | add_nc

    ml_weak_l8 = L8_36k & (p_off4_m >= 0.42) & (p_off4_m >= 0.40)
    s2_wplaced = place_weak_sets_l8(s2_nc | nbmg_offflat, nbmg_offflat, allowed_offflat, ml_weak_l8, segs, Z)

    d_loff12 = ndi.distance_transform_edt(~loff_12k)
    d_l8_36 = ndi.distance_transform_edt(~L8_36k)
    H_g, W_g = known.shape
    cand_thin = s2_wplaced & ~other_sets_mask & ~nbmg_offflat
    drop_thin = np.zeros_like(s2_wplaced)
    for k, sid in enumerate(s_ids, 1):
        if int(fl_idx.at[sid, "strong"]) != 0 or float(rc_idx.at[sid, "rate"]) >= 0.050:
            continue
        if int(op_idx.at[sid, "pc_all_27runs"]) == 1 or int(op_idx.at[sid, "ours3"]) == 1:
            continue
        rr, cc = np.asarray(strands_dict[sid]["rows"]), np.asarray(strands_dict[sid]["cols"])
        if float((d_loff12[rr, cc] <= 3.0).mean()) >= 0.25 or float((d_l8_36[rr, cc] <= 3.0).mean()) >= 0.25:
            continue
        if float((d_ds249[rr, cc] <= 3.0).mean()) >= 0.20:
            continue
        r0, r1, c0, c1 = max(rr.min() - 4, 0), min(rr.max() + 5, H_g), max(cc.min() - 4, 0), min(cc.max() + 5, W_g)
        px = np.argwhere(cand_thin[r0:r1, c0:c1] & (own_s[r0:r1, c0:c1] == k)) + [r0, c0]
        if 0 < (len(px) / rr.size) < 0.42 and len(px) >= 2:
            path = centre_line(rr.tolist(), cc.tolist()).astype(int)
            idx = ((px[:, None, :] - path[None, :, :]) ** 2).sum(-1).argmin(1)
            gone = px[np.argsort(idx, kind="stable")[1::2]]
            drop_thin[gone[:, 0], gone[:, 1]] = True
    s2_pre_new = (s2_wplaced & ~drop_thin) | nbmg_offflat

    cand_s2_l8 = (L8_040 | Loff_040) & allowed_offflat & (dk > 10.0)
    s2_chains_raw, _ = filter_clean_chains(
        cand_s2_l8, s2_pre_new, tr, dk, d_flat, az_known,
        p_off4_m, p_l4_m, p_pu_m, s1m_med, confirm_ov,
        min_len=7, lidar_edge=True, allow_piedmont_splay=False, min_straight_belt=0.83, min_straight_interior=0.88,
    )
    s2_chains = [
        (rr, cc) for rr, cc in s2_chains_raw
        if (float(p_off4_m[rr, cc].mean()) >= 0.44 and float(p_l4_m[rr, cc].mean()) >= 0.36)
        or (float(p_off4_m[rr, cc].mean()) >= 0.38 and float((near_pc27[rr, cc] | near_ds249[rr, cc] | near_fav[rr, cc]).mean()) >= 0.40)
    ]
    s2_add = np.zeros_like(s2_pre_new)
    for rr, cc in s2_chains:
        s2_add |= _dash_chain_coords(rr, cc, 3, known.shape)
    slot2, _ = prune_perp_spurs((s2_pre_new | (s2_add & allowed_offflat)) & scored, nbmg_offflat)
    slot2 &= scored

    # --- Tier B (Slot 3): Clean PU_Sharp + Loff4 + 1m scarp1m Discovery ---
    cand_s3_pu = (PU_T1 | PU_040) & allowed_offflat & (dk > 10.0)
    s3_chains_raw, _ = filter_clean_chains(
        cand_s3_pu, slot2, tr, dk, d_flat, az_known,
        p_off4_m, p_l4_m, p_pu_m, s1m_med, confirm_ov,
        min_len=7, lidar_edge=True, allow_piedmont_splay=True, min_straight_belt=0.82, min_straight_interior=0.88,
    )
    s3_chains = [
        (rr, cc) for rr, cc in s3_chains_raw
        if float(p_pu_m[rr, cc].mean()) >= 0.31
        and float(p_off4_m[rr, cc].mean()) >= 0.28
        and (
            float(s1m_med[rr, cc].mean()) >= 0.22
            or float((near_pc27[rr, cc] | near_ds249[rr, cc] | near_fav[rr, cc]).mean()) >= 0.25
            or float(p_off4_m[rr, cc].mean()) >= 0.35
        )
    ]
    s3_add = np.zeros_like(slot2)
    for rr, cc in s3_chains:
        four_way = (
            float(p_off4_m[rr, cc].mean()) >= 0.42
            and float(p_pu_m[rr, cc].mean()) >= 0.44
            and float(s1m_med[rr, cc].mean()) >= 0.35
            and float((near_pc27[rr, cc] | near_ds249[rr, cc]).mean()) >= 0.30
        )
        s3_add |= _dash_chain_coords(rr, cc, 2 if four_way else 3, known.shape)
    slot3, _ = prune_perp_spurs((slot2 | (s3_add & allowed_offflat)) & scored, nbmg_offflat)
    slot3 &= scored

    # --- Tier C (Slot 4 = Selected Submission id-333234): Belt 4-Way Solids + No-Lidar PC27 + Piedmont Scarps ---
    lab_s3, _ = ndi.label(slot3, np.ones((3, 3), dtype=bool))
    csz_s3 = np.bincount(lab_s3.ravel())
    dash_s3 = slot3 & (csz_s3[lab_s3] <= 2) & ~nbmg_offflat
    solid_s3 = slot3 & (csz_s3[lab_s3] > 2)
    near_dash_s3 = ndi.distance_transform_edt(~dash_s3) <= 2.5
    near_solid_s3 = ndi.distance_transform_edt(~solid_s3) <= 3.0

    cand_belt_solid = (PU_T1 | PU_040) & near_dash_s3 & ~near_solid_s3 & allowed_offflat & (d_flat <= 18.0) & (dk >= 16.0)
    solid_chains, _ = split_skeleton_into_1d_chains(cand_belt_solid, min_len=8)
    add_solid4 = np.zeros_like(slot3)
    rem_dash4 = np.zeros_like(slot3)
    for rr, cc in solid_chains:
        pts_s = [[tr.c + (int(c) + 0.5) * tr.a, tr.f + (int(r) + 0.5) * tr.e] for r, c in zip(rr, cc)]
        if (
            TG.measures(pts_s)["straight"] >= 0.84
            and float(p_off4_m[rr, cc].mean()) >= 0.42
            and float(p_pu_m[rr, cc].mean()) >= 0.44
            and float(s1m_med[rr, cc].mean()) >= 0.30
            and float((near_pc27[rr, cc] | near_ds249[rr, cc] | near_fav[rr, cc]).mean()) >= 0.30
        ):
            m_ch = np.zeros_like(slot3)
            m_ch[rr, cc] = True
            add_solid4 |= m_ch
            rem_dash4 |= (dash_s3 & (ndi.distance_transform_edt(~m_ch) <= 2.5))
    s4_mid = (slot3 & ~rem_dash4) | add_solid4

    cand_pc4 = pc27_12k & allowed_offflat & (dk > 12.0)
    pc4_chains_raw, _ = filter_clean_chains(
        cand_pc4, s4_mid, tr, dk, d_flat, az_known,
        p_off4_m, p_l4_m, p_pu_m, s1m_med, confirm_ov,
        min_len=7, lidar_edge=False, allow_piedmont_splay=False, min_straight_belt=0.83, min_straight_interior=0.89,
    )
    pc4_chains = [
        (rr, cc) for rr, cc in pc4_chains_raw
        if float((~lidar_cov[rr, cc]).mean()) >= 0.20
        or float((near_ds249[rr, cc] | near_fav[rr, cc]).mean()) >= 0.30
        or (float(p_pu_m[rr, cc].mean()) >= 0.34 and float(p_off4_m[rr, cc].mean()) >= 0.28)
    ]
    add_pc4 = np.zeros_like(s4_mid)
    for rr, cc in pc4_chains:
        add_pc4 |= _dash_chain_coords(rr, cc, 3, known.shape)
    s4_mid2 = s4_mid | (add_pc4 & allowed_offflat)

    cand_pied4 = PU_029_belt & allowed_offflat & (dk > 10.5) & (d_flat <= 16.0)
    pied4_chains_raw, _ = filter_clean_chains(
        cand_pied4, s4_mid2, tr, dk, d_flat, az_known,
        p_off4_m, p_l4_m, p_pu_m, s1m_med, confirm_ov,
        min_len=7, lidar_edge=True, allow_piedmont_splay=True, min_straight_belt=0.82, min_straight_interior=0.90, allow_interior=False,
    )
    pied4_chains = [
        (rr, cc) for rr, cc in pied4_chains_raw
        if float(p_pu_m[rr, cc].mean()) >= 0.27
        and float(p_off4_m[rr, cc].mean()) >= 0.24
        and (float(s1m_med[rr, cc].mean()) >= 0.25 or float((near_pc27[rr, cc] | near_ds249[rr, cc] | near_fav[rr, cc]).mean()) >= 0.25)
    ]
    add_pied4 = np.zeros_like(s4_mid2)
    for rr, cc in pied4_chains:
        add_pied4 |= _dash_chain_coords(rr, cc, 3, known.shape)

    slot4, _ = prune_perp_spurs((s4_mid2 | (add_pied4 & allowed_offflat)) & scored, nbmg_offflat)
    slot4 &= scored

    write_newonly(out_tif, slot4, prof)
    ver = verify_submission_geotiff(
        out_tif, paths.existing_faults_tif, flat_mask=flat_mask, trench_mask=trench_mask, expect_exact_id333234=expect_exact_sha
    )
    ver["elapsed_seconds"] = round(time.time() - t0, 1)
    ver["intermediate_px"] = {
        "m188": int(m188.sum()),
        "m191": int(m191.sum()),
        "m201": int(m201.sum()),
        "slot2": int(slot2.sum()),
        "slot3": int(slot3.sum()),
        "slot4_id333234": int(slot4.sum()),
    }
    return ver
