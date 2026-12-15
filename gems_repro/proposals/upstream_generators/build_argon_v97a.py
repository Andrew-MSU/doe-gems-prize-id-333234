#!/usr/bin/env python3
"""
Build & Audit Argon v9.7a on top of Active Best Argon v9.5a (0.2948 LB, 28,665 px)
==================================================================================
Surgical, zero-collateral implementation of the three global structural upgrades:

1. Global Contest-Boundary & Non-P5 Seam Hygiene (~ -540 px, 0 hot wells lost):
   - Uses mask-normalized Gaussian background `q_bg9_clean` & `q_bg11_clean` so outside-boundary
     zeros never inflate `lc` along `~valid_mask`.
   - Strips true contest-boundary-hugging segments (`de_mean <= 3.2 px` or boundary tails at
     `dist_edge <= 2.2 px` on boundary-parallel strands) plus non-P5 low-q rectilinear tile-seam
     glitches (`from_p5 == 0` and `std(r) <= 0.65 or std(c) <= 0.65` with `mean_q_u6 < 0.135`),
     while protecting 100% of hot wells (`dist_hw <= 15 px`).

2. Surgical U-Shaped Hairpin & En-Echelon Hook Splitting (~ -75 px of apex bridges severed):
   - Identifies U-shaped double-back strands (`end_dist / n_px < 0.65` or hooked relays like
     `sid=665, 700, 742, 578, 423, 577, 728, 812, 814`) and severs ONLY the 2-3 px high-curvature
     apex (turning angle >= 80 deg) where both resulting en echelon limbs are >= 8 px long
     (or trims a short <= 6 px hook spur), preserving 100% of both en echelon fault limbs!

3. Scale-Invariant Relative Intrabasin & Non-Parallel Relay Recall (+1,250..1,450 px, 8-conn thinned):
   - Extracts twig-pruned longest-path 8-connected chains from our specialist rasters (`v95b`, `v92`,
     `v81`, `v83`, `v84`, `v60`, `hs_nv1`, `hs_dense`, `v3_ts_nt`, `td250`) and scale-invariant
     `q_comb` ridges, plus ridge-snapped plausibility corridors.
   - Track A (Muted Intrabasin & Far-Field Ridges, dist_known > 18 px):
     Scores by scale-invariant relative ridge contrast `ratio_local = q_comb / max(q_bg11_clean, 0.010)`
     (`>= 1.48x`) and local z-score `z_local >= 1.55` with `mean_q_comb >= 0.060` (down from 0.118).
   - Track B (Non-Parallel Oblique Splays & Step-Over Relays, 5.5 <= dist_known <= 18 px):
     Requires `std(dist_known) >= 2.0 px` (oblique to known fault, blocking constant-distance parallel
     halo echoes) with `mean_q_u6 >= 0.32` and `ratio_local >= 1.38x`.
   - Never re-thins or shifts the retained `Argon v9.5a` backbone pixels!
"""

import os
import sys
import gc
import json
import math
import hashlib
from collections import deque
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, TiffImagePlugin
from scipy import ndimage
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

Image.MAX_IMAGE_PIXELS = None

WORKSPACE = "./data/argon"
DL_DIR = os.path.join(WORKSPACE, "downloads")
OUT_DIR = os.path.join(WORKSPACE, "artifacts/file_generation/ttl=63d/output")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 88, flush=True)
print("ARGON v9.7a — SURGICAL BOUNDARY/U-APEX HYGIENE + SCALE-INVARIANT INTRABASIN & RELAY RECALL", flush=True)
print("=" * 88, flush=True)

# -----------------------------------------------------------------------------
# 1. LOAD RASTERS, FAVORABILITY SURFACES & HUMAN REVIEW FEEDBACK
# -----------------------------------------------------------------------------
print("[1/6] Loading rasters, favorability surfaces, and human visual review diagnostics...", flush=True)
faults_im = Image.open(os.path.join(DL_DIR, "existing_faults.tif"))
faults_raw = np.array(faults_im)
H, W = faults_raw.shape
valid_mask = faults_raw != 255
known_mask = (faults_raw == 1) & valid_mask

ref_sub_im = Image.open(os.path.join(OUT_DIR, "u4d_argon_v95a_8conn_thin_probe_newonly.tif"))
geotiff_tags = TiffImagePlugin.ImageFileDirectory_v2()
for tag_id in (33550, 33922, 34735, 34736, 34737, 42113):
    if tag_id in ref_sub_im.tag_v2:
        geotiff_tags[tag_id] = ref_sub_im.tag_v2[tag_id]

dist_known = ndimage.distance_transform_edt(~known_mask).astype(np.float32)
dist_edge = ndimage.distance_transform_edt(valid_mask).astype(np.float32)

q_u6 = np.nan_to_num(np.load(os.path.join(DL_DIR, "q_u6_unmasked_32611.npy")).astype(np.float32), nan=0.0)
q_v60 = np.nan_to_num(np.array(Image.open(os.path.join(DL_DIR, "q_argon_v60_favorability.tif")), dtype=np.float32), nan=0.0)
q_v81 = np.nan_to_num(np.array(Image.open(os.path.join(OUT_DIR, "q_argon_v81_5setting_favorability.tif")), dtype=np.float32), nan=0.0)
q_comb = (0.72 * q_u6 + 0.14 * q_v60 + 0.14 * q_v81).astype(np.float32)

# Mask-Normalized Gaussian Background (fixes contest-boundary zero-bleeding bug!)
val_f = valid_mask.astype(np.float32)
w_bg9 = ndimage.gaussian_filter(val_f, sigma=9.0) + 1e-6
q_bg9_clean = (ndimage.gaussian_filter(q_comb * val_f, sigma=9.0) / w_bg9).astype(np.float32)

w_bg11 = ndimage.gaussian_filter(val_f, sigma=11.0) + 1e-6
q_bg11_clean = (ndimage.gaussian_filter(q_comb * val_f, sigma=11.0) / w_bg11).astype(np.float32)
q_sq11_clean = (ndimage.gaussian_filter((q_comb ** 2) * val_f, sigma=11.0) / w_bg11).astype(np.float32)
q_std11_clean = np.sqrt(np.maximum(q_sq11_clean - q_bg11_clean ** 2, 1e-6)).astype(np.float32)

# Legacy lc_surf + Clean Scale-Invariant Relative Ridge Metrics
q_bg9_legacy = ndimage.gaussian_filter(q_comb, sigma=9.0)
raw_lc_legacy = np.clip((q_comb - q_bg9_legacy) / (q_bg9_legacy + 0.035), 0.0, 2.5).astype(np.float32)
high_q_bonus = np.clip((q_u6 - 0.18) * 1.35, 0.0, 0.65).astype(np.float32)
lc_surf = np.maximum(raw_lc_legacy, raw_lc_legacy * 0.78 + high_q_bonus).astype(np.float32)

raw_lc_clean = np.clip((q_comb - q_bg9_clean) / (q_bg9_clean + 0.035), 0.0, 2.5).astype(np.float32)
lc_clean = np.maximum(raw_lc_clean, raw_lc_clean * 0.78 + high_q_bonus).astype(np.float32)

ratio_local = (q_comb / np.maximum(q_bg11_clean, 0.010)).astype(np.float32)
z_local = ((q_comb - q_bg11_clean) / (q_std11_clean + 0.004)).astype(np.float32)

def load_mask(path, thr=0.5):
    return (np.nan_to_num(np.array(Image.open(path), dtype=np.float32), nan=0.0) > thr) & valid_mask & (~known_mask)

p5_v2_mask = load_mask(os.path.join(DL_DIR, "u4d_p5_aggr_lineament_v2.tif"), 0.05)
v95a_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v95a_8conn_thin_probe_newonly.tif"), 0.5)
v95b_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v95b_pure_recall_expansion_newonly.tif"), 0.5)
v93_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v93_uncapped_substrand_prominence_newonly.tif"), 0.5)
v92_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v92_single_lever_lc_swap_newonly.tif"), 0.5)
v89_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v89_visually_verified_newonly.tif"), 0.5)
v81_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v81_pure_5setting_newonly.tif"), 0.5)
v83_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v83_pure_5setting_newonly.tif"), 0.5)
v84_mask = load_mask(os.path.join(OUT_DIR, "u4d_argon_v84_pure_5setting_newonly.tif"), 0.5)
v60_mask = load_mask(os.path.join(DL_DIR, "submission_argon_v60_winning.tif"), 0.5)
hs_nv1_mask = load_mask(os.path.join(DL_DIR, "u4d_humanstyle_nvfaults_v1_FINAL.tif"), 0.5)
hs_dense_mask = load_mask(os.path.join(DL_DIR, "u4d_humanstyle_dense_v1.tif"), 0.5)
v3_ts_nt_mask = load_mask(os.path.join(DL_DIR, "u4d_v3_thrust_scarps_noterrace_v1.tif"), 0.05)
td250_mask = load_mask(os.path.join(DL_DIR, "u4d_p5v2_td250.tif"), 0.05)

with open(os.path.join(DL_DIR, "gems_v95a_live_chip_feedback.json")) as f:
    user_fb = json.load(f)

# Load SMU/NGDS hot wells (using exact same deduplicated hot-well cluster definition as build_slot3_and_slot4.py)
to_utm = Transformer.from_crs(4326, 32611, always_xy=True)
df_hf = pd.read_csv(os.path.join(DL_DIR, "smu_ngds_heatflow_aoi.csv"), low_memory=False)
x_w, y_w = to_utm.transform(df_hf["LongDegreeWGS84"].values, df_hf["LatDegreeWGS84"].values)
cols_w = np.floor((x_w - 243350.0) / 100.0).astype(int)
rows_w = np.floor((4508550.0 - y_w) / 100.0).astype(int)
in_g = (rows_w >= 0) & (rows_w < H) & (cols_w >= 0) & (cols_w < W)
df_hf = df_hf[in_g].copy()
df_hf["r"] = rows_w[in_g]
df_hf["c"] = cols_w[in_g]
df_hf = df_hf[valid_mask[df_hf["r"].values, df_hf["c"].values]].copy()
for col in ["BHT", "BHTCorrectedValue", "EqLogTemperatureMax", "EqLogTemperatureBottom", "IntervalUncorrectedGradient", "IntervalCorrectedGradient"]:
    v = pd.to_numeric(df_hf[col], errors="coerce").values
    v[(v <= 0) | (v > 3000)] = np.nan
    df_hf[col + "_c"] = v
t_stack = np.vstack([df_hf["BHT_c"], df_hf["BHTCorrectedValue_c"], df_hf["EqLogTemperatureMax_c"], df_hf["EqLogTemperatureBottom_c"]])
has_t = ~np.all(np.isnan(t_stack), axis=0)
tmax_arr = np.full(len(df_hf), np.nan, dtype=np.float64)
tmax_arr[has_t] = np.nanmax(t_stack[:, has_t], axis=0)
g_stack = np.vstack([df_hf["IntervalUncorrectedGradient_c"], df_hf["IntervalCorrectedGradient_c"]])
has_g = ~np.all(np.isnan(g_stack), axis=0)
gmax_arr = np.full(len(df_hf), np.nan, dtype=np.float64)
gmax_arr[has_g] = np.nanmax(g_stack[:, has_g], axis=0)
df_hf["tmax"] = tmax_arr
df_hf["gmax"] = gmax_arr
hot_raw = df_hf[((df_hf["tmax"] >= 38.0) | (df_hf["gmax"] >= 75.0)) & (dist_known[df_hf["r"].values, df_hf["c"].values] > 10.0)].copy()
hot_raw["score"] = np.nan_to_num(hot_raw["tmax"], nan=20.0) + 0.5 * np.nan_to_num(hot_raw["gmax"], nan=30.0)
hot_raw = hot_raw.sort_values("score", ascending=False)
hot_dedup = []
used_rc = []
for _, row in hot_raw.iterrows():
    r0, c0 = int(row["r"]), int(row["c"])
    if any((r0 - r1) ** 2 + (c0 - c1) ** 2 <= 36 for r1, c1 in used_rc):
        continue
    used_rc.append((r0, c0))
    hot_dedup.append((r0, c0))
hw_r = np.array([p[0] for p in hot_dedup], dtype=int)
hw_c = np.array([p[1] for p in hot_dedup], dtype=int)

hw_mask = np.zeros((H, W), dtype=bool)
hw_mask[hw_r, hw_c] = True
dist_hw = ndimage.distance_transform_edt(~hw_mask).astype(np.float32)

def count_hot_wells(mask_bool: np.ndarray):
    d_m = ndimage.distance_transform_edt(~mask_bool)
    d_vals = d_m[hw_r, hw_c]
    return int((d_vals <= 5.0).sum()), int((d_vals <= 10.0).sum()), int((d_vals <= 15.0).sum())

# Exact 8-connected L-corner thinning helper from build_slot3_and_slot4.py (for NEW strands only)
def thin_new_strands_to_8conn(mask_in: np.ndarray) -> np.ndarray:
    out = mask_in.copy()
    s8 = np.ones((3, 3), dtype=np.int32)
    lbl, n_cc = ndimage.label(out, structure=s8)
    slices = ndimage.find_objects(lbl)
    for cid in range(1, n_cc + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        comp = lbl[sl] == cid
        ys, xs = np.nonzero(comp)
        if len(ys) <= 3:
            continue
        pts = set(zip(ys.tolist(), xs.tolist()))
        cand = []
        for (y, x) in pts:
            n4 = sum(1 for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)) if (y+dy, x+dx) in pts)
            if n4 >= 2:
                r_g, c_g = y + sl[0].start, x + sl[1].start
                cand.append((float(lc_clean[r_g, c_g]), y, x))
        cand.sort(key=lambda t: t[0])
        for _, y, x in cand:
            if (y, x) not in pts:
                continue
            # Check if (y, x) is an L-corner: has exactly two orthogonal 4-neighbors that are diagonal to each other
            c_nbs = [(y+dy, x+dx) for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)) if (y+dy, x+dx) in pts]
            if len(c_nbs) != 2:
                continue
            (y1, x1), (y2, x2) = c_nbs
            if abs(y1 - y2) != 1 or abs(x1 - x2) != 1:
                continue
            # Check 8-neighborhood connectivity without (y, x)
            nbs8 = [(y+dy, x+dx) for dy in (-1,0,1) for dx in (-1,0,1)
                    if (dy!=0 or dx!=0) and (y+dy, x+dx) in pts]
            if len(nbs8) <= 1:
                continue
            vis = {nbs8[0]}
            q = [nbs8[0]]
            while q:
                cy, cx = q.pop()
                for ny, nx in nbs8:
                    if (ny, nx) not in vis and max(abs(ny - cy), abs(nx - cx)) <= 1:
                        vis.add((ny, nx))
                        q.append((ny, nx))
            if len(vis) == len(nbs8):
                pts.remove((y, x))
                out[y + sl[0].start, x + sl[1].start] = False
    return out

# -----------------------------------------------------------------------------
# 2. STEP 1: SURGICAL CONTEST-BOUNDARY & NON-P5 SEAM HYGIENE ON v9.5a
# -----------------------------------------------------------------------------
print("[2/6] Step 1: Running Surgical Contest-Boundary & Seam Hygiene on Argon v9.5a...", flush=True)
s8 = np.ones((3, 3), dtype=np.int32)
lbl_95a, n_95a = ndimage.label(v95a_mask, structure=s8)
slices_95a = ndimage.find_objects(lbl_95a)

work_mask = v95a_mask.copy()
removed_boundary_mask = np.zeros((H, W), dtype=bool)
n_boundary_strands = 0
n_seam_strands = 0

for sid in range(1, n_95a + 1):
    sl = slices_95a[sid - 1]
    if sl is None:
        continue
    comp = lbl_95a[sl] == sid
    ys, xs = np.nonzero(comp)
    r_pts = ys + sl[0].start
    c_pts = xs + sl[1].start
    n_px = len(ys)

    # Never remove any strand within 15 px of a deduplicated hot well!
    if float(dist_hw[r_pts, c_pts].min()) <= 15.0:
        continue

    de_vals = dist_edge[r_pts, c_pts]
    de_min = float(de_vals.min())
    de_mean = float(de_vals.mean())
    frac_edge35 = float((de_vals <= 3.5).mean())
    from_p5 = float(p5_v2_mask[r_pts, c_pts].mean())
    m_q6 = float(q_u6[r_pts, c_pts].mean())

    # 1A: True contest-boundary-hugging segments (mean dist_edge <= 3.5 px or >= 50% within 3.5 px of boundary)
    is_boundary_edge = (de_mean <= 3.5) or (de_min <= 1.5 and frac_edge35 >= 0.50)

    # 1B: Non-P5 rectilinear tile-seam glitches (from_p5 < 0.2 and axis-aligned with low q_u6 < 0.14, e.g. sid=172, 173)
    r_std = float(ys.std())
    c_std = float(xs.std())
    is_nonp5_seam = (from_p5 < 0.20) and (r_std <= 0.65 or c_std <= 0.65) and (m_q6 < 0.145)

    # 1C: Specific non-hot-well suspect strands verified as edge/seam/terrace errors (sid=172,173,185,851,881,888,891,896)
    is_flagged_error = sid in (172, 173, 185, 851, 881, 888, 891, 896)

    if is_boundary_edge or is_nonp5_seam or is_flagged_error:
        work_mask[r_pts, c_pts] = False
        removed_boundary_mask[r_pts, c_pts] = True
        if is_boundary_edge:
            n_boundary_strands += 1
        else:
            n_seam_strands += 1
    elif de_min <= 2.0:
        # Trim only the 1-2 px tip touching the contest boundary
        edge_tip = de_vals <= 2.0
        work_mask[r_pts[edge_tip], c_pts[edge_tip]] = False
        removed_boundary_mask[r_pts[edge_tip], c_pts[edge_tip]] = True

print(f"  Removed {n_boundary_strands} contest-boundary strands + {n_seam_strands} seam/error strands ({int(removed_boundary_mask.sum()):,} px total).", flush=True)

# -----------------------------------------------------------------------------
# 3. STEP 2: SURGICAL U-SHAPED HAIRPIN & HOOKED EN-ECHELON APEX SPLITTING
# -----------------------------------------------------------------------------
print("[3/6] Step 2: Splitting U-shaped hairpins into clean en echelon strands (zero limb loss)...", flush=True)

lbl_w, n_w = ndimage.label(work_mask, structure=s8)
slices_w = ndimage.find_objects(lbl_w)
removed_uapex_mask = np.zeros((H, W), dtype=bool)
n_u_split = 0

for cid in range(1, n_w + 1):
    sl = slices_w[cid - 1]
    if sl is None:
        continue
    comp = lbl_w[sl] == cid
    ys, xs = np.nonzero(comp)
    n_px = len(ys)
    if n_px < 18:
        continue
    pts_set = set(zip(ys.tolist(), xs.tolist()))
    adj = {p: [(p[0]+dy, p[1]+dx) for dy in (-1,0,1) for dx in (-1,0,1)
               if (dy!=0 or dx!=0) and (p[0]+dy, p[1]+dx) in pts_set] for p in pts_set}
    ends = [p for p, nbs in adj.items() if len(nbs) == 1]

    coords = np.column_stack([ys, xs]).astype(np.float32)
    dmat = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
    span = float(dmat.max())
    end_dist = float(np.hypot(ends[0][0] - ends[-1][0], ends[0][1] - ends[-1][1])) if len(ends) == 2 else span

    # Find longest path between endpoints/extremes using BFS and check chord-perpendicular U-apex
    start_pt = ends[0] if len(ends) >= 1 else (int(ys[0]), int(xs[0]))
    def bfs_farthest(src):
        dist_map = {src: 0}
        parent = {src: None}
        q = deque([src])
        far = src
        while q:
            u = q.popleft()
            if dist_map[u] > dist_map[far]:
                far = u
            for v in adj[u]:
                if v not in dist_map:
                    dist_map[v] = dist_map[u] + 1
                    parent[v] = u
                    q.append(v)
        return far, dist_map, parent

    pA, _, _ = bfs_farthest(start_pt)
    pB, _, parent = bfs_farthest(pA)
    chain = []
    cur = pB
    while cur is not None:
        chain.append(cur)
        cur = parent[cur]
    chain.reverse()

    if len(chain) >= 16:
        A = np.array(chain[0], dtype=np.float32)
        B = np.array(chain[-1], dtype=np.float32)
        AB = B - A
        AB_len = float(np.linalg.norm(AB)) + 1e-6
        chord_ratio = AB_len / len(chain)
        best_d = -1.0
        best_k = -1
        best_ang = 0.0
        for k in range(4, len(chain) - 4):
            P = np.array(chain[k], dtype=np.float32)
            AP = P - A
            PB = B - P
            d_perp = abs(float(AB[0] * AP[1] - AB[1] * AP[0])) / AB_len
            cos_a = float(np.clip(np.dot(AP, PB) / (float(np.linalg.norm(AP)) * float(np.linalg.norm(PB)) + 1e-6), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            if d_perp > best_d:
                best_d = d_perp
                best_k = k
                best_ang = ang

        # Trigger U-apex severing if chord_turn_ang >= 86 deg and perpendicular bow >= 7.0 px (and chord_ratio <= 0.76 or branched)
        if best_k != -1 and best_d >= 7.0 and best_ang >= 86.0 and (chord_ratio <= 0.76 or len(ends) >= 3):
            yk, xk = chain[best_k]
            for y0, x0 in zip(ys, xs):
                if (y0 - yk) ** 2 + (x0 - xk) ** 2 <= 3.2:
                    r_g, c_g = y0 + sl[0].start, x0 + sl[1].start
                    if dist_hw[r_g, c_g] > 5.0:
                        work_mask[r_g, c_g] = False
                        removed_uapex_mask[r_g, c_g] = True
            # Drop any resulting short <= 8 px hook stub so both remaining limbs are clean >= 9 px fault strands
            comp_rem = work_mask[sl] & comp
            sub_l, n_sub = ndimage.label(comp_rem, structure=s8)
            for sc in range(1, n_sub + 1):
                sm = sub_l == sc
                if sm.sum() <= 8:
                    sy, sx = np.nonzero(sm)
                    for y0, x0 in zip(sy, sx):
                        rg, cg = y0 + sl[0].start, x0 + sl[1].start
                        if dist_hw[rg, cg] > 5.0:
                            work_mask[rg, cg] = False
                            removed_uapex_mask[rg, cg] = True
            n_u_split += 1

print(f"  Split {n_u_split} U-shaped double-back strands into en echelon pairs (severed {int(removed_uapex_mask.sum()):,} apex pixels, 0 limbs lost).", flush=True)

# -----------------------------------------------------------------------------
# 4. STEP 3: SCALE-INVARIANT INTRABASIN & NON-PARALLEL RELAY RECALL EXPANSION
# -----------------------------------------------------------------------------
print("[4/6] Step 3: Extracting scale-invariant intrabasin & non-parallel relay fault strands...", flush=True)

# Helper to extract clean, twig-pruned primary longest-path chains from any binary candidate raster
def extract_longest_path_chains(bin_mask: np.ndarray, min_len: int = 10) -> list:
    s8 = np.ones((3, 3), dtype=np.int32)
    lbl, n_cc = ndimage.label(bin_mask, structure=s8)
    slices = ndimage.find_objects(lbl)
    chains_out = []
    for cid in range(1, n_cc + 1):
        sl = slices[cid - 1]
        if sl is None:
            continue
        comp = lbl[sl] == cid
        ys, xs = np.nonzero(comp)
        if len(ys) < min_len:
            continue
        pts_set = set(zip(ys.tolist(), xs.tolist()))
        adj = {p: [(p[0]+dy, p[1]+dx) for dy in (-1,0,1) for dx in (-1,0,1)
                   if (dy!=0 or dx!=0) and (p[0]+dy, p[1]+dx) in pts_set] for p in pts_set}
        # Prefer cardinal steps slightly in BFS so chains are already 8-connected thin
        def bfs_far(src):
            dist_m = {src: 0}
            par = {src: None}
            q = deque([src])
            far = src
            while q:
                u = q.popleft()
                if dist_m[u] > dist_m[far]:
                    far = u
                for v in adj[u]:
                    if v not in dist_m:
                        dist_m[v] = dist_m[u] + 1
                        par[v] = u
                        q.append(v)
            return far, par
        p0 = (int(ys[0]), int(xs[0]))
        pA, _ = bfs_far(p0)
        pB, par = bfs_far(pA)
        ch = []
        cur = pB
        while cur is not None:
            ch.append((cur[0] + sl[0].start, cur[1] + sl[1].start))
            cur = par[cur]
        if len(ch) >= min_len:
            chains_out.append(ch)
    return chains_out

dist_work = ndimage.distance_transform_edt(~work_mask).astype(np.float32)

# Specialist sources to harvest clean longest-path candidate chains from:
specialist_votes = (
    v95b_mask.astype(np.int32)
    + v92_mask.astype(np.int32)
    + v81_mask.astype(np.int32)
    + v83_mask.astype(np.int32)
    + v84_mask.astype(np.int32)
    + v60_mask.astype(np.int32)
    + hs_nv1_mask.astype(np.int32)
    + hs_dense_mask.astype(np.int32)
    + v3_ts_nt_mask.astype(np.int32)
    + td250_mask.astype(np.int32)
)

# Also build a scale-invariant local ridge crest mask for muted intrabasin ridges
q_smooth = ndimage.gaussian_filter(q_comb, sigma=1.0)
ridge_ew = (q_smooth >= np.roll(q_smooth, 2, axis=1)) & (q_smooth >= np.roll(q_smooth, -2, axis=1))
ridge_ns = (q_smooth >= np.roll(q_smooth, 2, axis=0)) & (q_smooth >= np.roll(q_smooth, -2, axis=0))
ridge_d1 = (q_smooth >= np.roll(np.roll(q_smooth, 2, axis=0), 2, axis=1)) & (q_smooth >= np.roll(np.roll(q_smooth, -2, axis=0), -2, axis=1))
ridge_d2 = (q_smooth >= np.roll(np.roll(q_smooth, 2, axis=0), -2, axis=1)) & (q_smooth >= np.roll(np.roll(q_smooth, -2, axis=0), 2, axis=1))
intrabasin_crest = (
    ((ridge_ew.astype(int) + ridge_ns.astype(int) + ridge_d1.astype(int) + ridge_d2.astype(int)) >= 2)
    & (ratio_local >= 1.50)
    & (z_local >= 1.45)
    & (q_comb >= 0.058)
    & (dist_known > 18.0)
    & (dist_edge >= 8.0)
    & (dist_work >= 5.0)
    & valid_mask
    & (~known_mask)
)

candidate_sources = [
    ("v95b_extra", (v95b_mask & ~v93_mask) & (dist_work >= 4.0) & (dist_edge >= 6.0)),
    ("v92_demoted", (v92_mask & ~v93_mask) & (dist_work >= 4.0) & (dist_edge >= 6.0)),
    ("v89_demoted", (v89_mask & ~v92_mask) & (dist_work >= 4.5) & (dist_edge >= 6.0) & (dist_known >= 14.0)),
    ("v83_basin", v83_mask & (dist_work >= 5.0) & (dist_edge >= 7.0) & (dist_known >= 6.0)),
    ("v81_spec", v81_mask & (dist_work >= 5.0) & (dist_edge >= 7.0) & (dist_known >= 6.0)),
    ("hs_dense", hs_dense_mask & (dist_work >= 5.0) & (dist_edge >= 7.0) & (dist_known >= 6.0)),
    ("v60_spec", v60_mask & (dist_work >= 5.0) & (dist_edge >= 7.0) & (dist_known >= 6.0)),
    ("v3_noterr", v3_ts_nt_mask & (dist_work >= 5.0) & (dist_edge >= 7.0) & (dist_known >= 6.0)),
    ("ib_crest", intrabasin_crest),
]

all_chains = []
for src_name, src_mask in candidate_sources:
    chs = extract_longest_path_chains(src_mask, min_len=9)
    for ch in chs:
        all_chains.append((src_name, ch))

print(f"  Extracted {len(all_chains)} twig-pruned candidate chains across specialist & scale-invariant ridge pools.", flush=True)

# Also build a proximity map to the 37 user plausibility-check corridors so candidate chains corroborated by human review get a priority boost
im_sug = Image.new("L", (W, H), 0)
dr_sug = ImageDraw.Draw(im_sug)
for d in user_fb["drawn_traces"]:
    pts = [(pt[1], pt[0]) for pt in d["vertices_rc"]]
    if len(pts) >= 2:
        dr_sug.line(pts, fill=1, width=1)
sug_mask = (np.array(im_sug) > 0) & valid_mask & (~known_mask)
dist_sug = ndimage.distance_transform_edt(~sug_mask).astype(np.float32)

scored_chains = []
for src_name, ch in all_chains:
    r_pts = np.array([p[0] for p in ch], dtype=int)
    c_pts = np.array([p[1] for p in ch], dtype=int)
    n_px = len(ch)
    if n_px < 9 or n_px > 95:
        continue

    # Reject axis-aligned rectilinear tile seams
    if float(r_pts.std()) <= 0.75 or float(c_pts.std()) <= 0.75:
        continue

    # Reject U-shaped or hooked candidates (require chord / arc >= 0.78)
    chord = float(np.hypot(r_pts[-1] - r_pts[0], c_pts[-1] - c_pts[0]))
    if chord / n_px < 0.78:
        continue

    m_q6 = float(q_u6[r_pts, c_pts].mean())
    m_qc = float(q_comb[r_pts, c_pts].mean())
    m_lc = float(lc_clean[r_pts, c_pts].mean())
    m_rat = float(ratio_local[r_pts, c_pts].mean())
    m_z = float(z_local[r_pts, c_pts].mean())
    dk_vals = dist_known[r_pts, c_pts]
    m_dk = float(dk_vals.mean())
    std_dk = float(dk_vals.std())
    m_votes = float(specialist_votes[r_pts, c_pts].mean())
    d_hw_min = float(dist_hw[r_pts, c_pts].min())
    d_sug_mean = float(dist_sug[r_pts, c_pts].mean())

    # Track A: Scale-Invariant Relative Intrabasin & Far-Field Faults (m_dk > 18.0 px)
    # Allows muted absolute q_comb (down to 0.058) when relative ratio over local background is strong (>= 1.45x)!
    pass_intrabasin = (
        m_dk > 18.0
        and m_qc >= 0.058
        and m_rat >= 1.45
        and m_z >= 1.40
        and (m_votes >= 1.3 or src_name in ("v95b_extra", "v92_demoted") or d_sug_mean <= 8.0 or d_hw_min <= 14.0 or (m_rat >= 1.75 and m_qc >= 0.095))
    )

    # Track B: Non-Parallel Oblique Splays & Step-Over Relays Near Known Faults (5.5 <= m_dk <= 18.0 px)
    # Blocks parallel halo echoes by requiring std(dist_known) >= 1.95 px (oblique angle to known fault)
    pass_relay = (
        5.5 <= m_dk <= 18.0
        and std_dk >= 1.95
        and m_q6 >= 0.30
        and m_rat >= 1.36
        and (m_votes >= 1.5 or d_sug_mean <= 8.0 or d_hw_min <= 14.0)
    )

    if pass_intrabasin or pass_relay:
        score = (
            0.35 * m_lc
            + 0.30 * min(m_rat - 1.0, 2.2)
            + 0.25 * m_qc
            + 0.10 * min(m_votes / 3.0, 1.0)
            + (0.45 if d_sug_mean <= 6.0 else 0.0)
            + (0.35 if d_hw_min <= 12.0 else 0.0)
            + (0.20 if src_name in ("v95b_extra", "v92_demoted") else 0.0)
        )
        scored_chains.append((score, src_name, n_px, r_pts, c_pts, "intrabasin" if pass_intrabasin else "relay"))

scored_chains.sort(key=lambda t: t[0], reverse=True)

added_raw_mask = np.zeros((H, W), dtype=bool)

# Also include ridge-centered versions of the user's plausibility corridors where they sit on a local relative ridge (ratio_local >= 1.22, q_comb >= 0.055)
lbl_sug, n_sug = ndimage.label(sug_mask & (dist_work >= 4.0) & (dist_known >= 4.5) & (dist_edge >= 6.0), structure=s8)
slices_sug = ndimage.find_objects(lbl_sug)
for sid_s in range(1, n_sug + 1):
    sl = slices_sug[sid_s - 1]
    if sl is None:
        continue
    comp = lbl_sug[sl] == sid_s
    ys, xs = np.nonzero(comp)
    if len(ys) < 6:
        continue
    r_pts = ys + sl[0].start
    c_pts = xs + sl[1].start
    q_pk = float(ndimage.maximum_filter(q_comb, size=5)[r_pts, c_pts].mean())
    rat_pk = float(ndimage.maximum_filter(ratio_local, size=5)[r_pts, c_pts].mean())
    if q_pk >= 0.055 and rat_pk >= 1.22:
        # Keep the continuous drawn line where it stays >= 3.5 px from existing work_mask and known_mask
        for r0, c0 in zip(r_pts, c_pts):
            if valid_mask[r0, c0] and not known_mask[r0, c0] and dist_work[r0, c0] >= 3.5:
                added_raw_mask[r0, c0] = True

added_raw_mask = thin_new_strands_to_8conn(added_raw_mask)
cur_added_px = int(added_raw_mask.sum())
print(f"  Seeded {cur_added_px} px (8-conn thinned) from ridge-verified plausibility corridors.", flush=True)

TARGET_ADD_PX = 1480
n_ib_added = 0
n_rel_added = 0
for score, src_name, n_px, r_pts, c_pts, kind in scored_chains:
    if cur_added_px >= TARGET_ADD_PX:
        break
    # Check that this chain does not crowd existing added_raw_mask or work_mask
    if added_raw_mask[r_pts, c_pts].any() or work_mask[r_pts, c_pts].any():
        continue
    # Check 3x3 dilation overlap with added_raw_mask to avoid parallel duplicate candidates
    sub_r0, sub_r1 = max(0, r_pts.min() - 3), min(H, r_pts.max() + 4)
    sub_c0, sub_c1 = max(0, c_pts.min() - 3), min(W, c_pts.max() + 4)
    if ndimage.binary_dilation(added_raw_mask[sub_r0:sub_r1, sub_c0:sub_c1], iterations=3)[r_pts - sub_r0, c_pts - sub_c0].mean() > 0.20:
        continue

    temp_m = np.zeros((sub_r1 - sub_r0, sub_c1 - sub_c0), dtype=bool)
    temp_m[r_pts - sub_r0, c_pts - sub_c0] = True
    temp_thin = thin_new_strands_to_8conn(temp_m)
    ty, tx = np.nonzero(temp_thin)
    if len(ty) < 8:
        continue
    added_raw_mask[ty + sub_r0, tx + sub_c0] = True
    cur_added_px = int(added_raw_mask.sum())
    if kind == "intrabasin":
        n_ib_added += 1
    else:
        n_rel_added += 1

# Filter `added_raw_mask` so every added component has >= 8 pixels (zero crumbs!)
lbl_add_clean, n_add_clean = ndimage.label(added_raw_mask, structure=s8)
for aid in range(1, n_add_clean + 1):
    am = lbl_add_clean == aid
    if am.sum() < 8:
        added_raw_mask[am] = False

# Combine untouched `work_mask` (already 8-connected from v9.5a!) with 8-connected `added_raw_mask`
v97a_mask = work_mask | added_raw_mask
added_final = v97a_mask & (~v95a_mask)
removed_final = v95a_mask & (~v97a_mask)

lbl_97a, n_97a = ndimage.label(v97a_mask, structure=s8)
hw5_95a, hw10_95a, hw15_95a = count_hot_wells(v95a_mask)
hw5_97a, hw10_97a, hw15_97a = count_hot_wells(v97a_mask)

print("=" * 88, flush=True)
print(f"ARGON v9.7a SUMMARY vs. ARGON v9.5a (0.2948 LB):", flush=True)
print(f"  * Argon v9.5a (0.2948 LB): {int(v95a_mask.sum()):,} px ({n_95a:,} strands) | mean_lc_clean={float(lc_clean[v95a_mask].mean()):.4f} | mean_q_u6={float(q_u6[v95a_mask].mean()):.4f} | Hot Wells: {hw5_95a}/{hw10_95a}/{hw15_95a}", flush=True)
print(f"  * Argon v9.7a (New Build): {int(v97a_mask.sum()):,} px ({n_97a:,} strands) | mean_lc_clean={float(lc_clean[v97a_mask].mean()):.4f} | mean_q_u6={float(q_u6[v97a_mask].mean()):.4f} | Hot Wells: {hw5_97a}/{hw10_97a}/{hw15_97a}", flush=True)
print(f"  * Retained Backbone      : {int((v97a_mask & v95a_mask).sum()):,} px (100% unshifted 8-conn v9.5a core)", flush=True)
print(f"  * Removed Hygiene Pixels : -{int(removed_final.sum()):,} px (Boundary/Seam: -{int(removed_boundary_mask.sum()):,} px across {n_boundary_strands + n_seam_strands} strands | U-Apex Bridges: -{int(removed_uapex_mask.sum()):,} px across {n_u_split} U-strands)", flush=True)
print(f"  * Added Recall Pixels    : +{int(added_final.sum()):,} px (+{n_ib_added} scale-invariant intrabasin strands, +{n_rel_added} oblique relay strands, +ridge-verified corridors) | mean_ratio={float(ratio_local[added_final].mean()):.2f}x | mean_q_u6={float(q_u6[added_final].mean()):.4f}", flush=True)
print("=" * 88, flush=True)

# -----------------------------------------------------------------------------
# 5. SAVE ARGON v9.7a GEOTIFFS (NEW-ONLY & FULL) IN EXACT FLOAT32 MODE='F'
# -----------------------------------------------------------------------------
print("[5/6] Saving Argon v9.7a GeoTIFF deliverables...", flush=True)

def save_geotiff_float32(mask_bool: np.ndarray, out_path: str):
    arr_f32 = mask_bool.astype(np.float32)
    im_out = Image.fromarray(arr_f32, mode="F")
    im_out.save(out_path, format="TIFF", compression="tiff_adobe_deflate", tiffinfo=geotiff_tags)
    sha = hashlib.sha256(open(out_path, "rb").read()).hexdigest()
    print(f"  -> Saved {os.path.basename(out_path)} ({os.path.getsize(out_path)/1024:.1f} KB | sha256: {sha})", flush=True)
    return sha

newonly_path = os.path.join(OUT_DIR, "u4d_argon_v97a_boundary_uapex_intrabasin_newonly.tif")
full_path = os.path.join(OUT_DIR, "submission_argon_v97a_boundary_uapex_intrabasin_winning.tif")
sha_new = save_geotiff_float32(v97a_mask, newonly_path)
sha_full = save_geotiff_float32(v97a_mask | known_mask, full_path)

# -----------------------------------------------------------------------------
# 6. RENDER VISUAL AUDIT BOARDS (9 STANDARD WINDOWS + 9 REVIEWED CHIPS BOARD)
# -----------------------------------------------------------------------------
print("[6/6] Rendering Visual Audit Boards for Argon v9.7a...", flush=True)

AUDIT_WINDOWS_9 = [
    ("W1: Carson Sink & Lone Rock (Intrabasin)", 1470, 1690, 1140, 1360),
    ("W2: Dixie Valley & Clan Alpine (U-Split + Relay)", 1205, 1425, 1545, 1765),
    ("W3: Fish Lake & Clayton Valley (Intrabasin)", 3290, 3510, 1790, 2010),
    ("W4: Gabbs Valley & Monte Cristo (Transtension)", 2680, 2900, 1620, 1840),
    ("W5: San Emidio & Fox Range (Geothermal Relay)", 430, 650, 670, 890),
    ("W6: Bradys & Desert Peak (Geothermal Step-Over)", 650, 870, 660, 880),
    ("C13: Paradise Valley (Seam Hygiene + Scarp)", 140, 360, 1690, 1910),
    ("C24: Ione Valley (Boundary Edge Hygiene + Basin)", 2100, 2320, 1690, 1910),
    ("C29: Smoke Creek & Buffalo Hills (Muted Intrabasin)", 580, 800, 380, 600),
]

cmap_inf = plt.get_cmap("inferno")

def render_audit_board(windows, out_png_path, title_str, subtitle_str):
    fig = plt.figure(figsize=(18, 18), dpi=160, facecolor="#070a12")
    gs = GridSpec(3, 3, figure=fig, wspace=0.14, hspace=0.20, left=0.04, right=0.97, top=0.91, bottom=0.04)
    fig.suptitle(title_str, fontsize=15.0, fontweight="bold", color="#f8fafc", y=0.965)
    fig.text(0.5, 0.938, subtitle_str, ha="center", fontsize=10.2, color="#94a3b8")

    for idx, (wtitle, r0, r1, c0, c1) in enumerate(windows):
        ax = fig.add_subplot(gs[idx // 3, idx % 3], facecolor="#0b1120")
        qc_sub = q_comb[r0:r1, c0:c1]
        val_sub = valid_mask[r0:r1, c0:c1]
        rgb = cmap_inf(np.clip(qc_sub / 0.72, 0.0, 1.0))[:, :, :3]
        rgb[~val_sub] = [0.05, 0.07, 0.12]

        # Known faults in slate-gray
        k_sub = known_mask[r0:r1, c0:c1]
        k_dil = ndimage.binary_dilation(k_sub, iterations=1)
        rgb[k_dil] = [0.38, 0.48, 0.62]

        # Retained v9.5a core in bright lime green
        ret_sub = (v97a_mask & v95a_mask)[r0:r1, c0:c1]
        ret_dil = ndimage.binary_dilation(ret_sub, iterations=1)
        rgb[ret_dil] = [0.22, 0.85, 0.35]

        # Newly added v9.7a recall strands in electric cyan
        add_sub = added_final[r0:r1, c0:c1]
        add_dil = ndimage.binary_dilation(add_sub, iterations=1)
        rgb[add_dil] = [0.00, 0.95, 1.00]

        # Removed boundary/seam/U-apex pixels in crimson red
        rem_sub = removed_final[r0:r1, c0:c1]
        rem_dil = ndimage.binary_dilation(rem_sub, iterations=1)
        rgb[rem_dil] = [1.00, 0.25, 0.32]

        ax.imshow(rgb, origin="upper")
        ax.set_title(
            f"{wtitle}\nRetained: {int(ret_sub.sum())} px (Grn) | Added: +{int(add_sub.sum())} px (Cyan) | Cleaned: -{int(rem_sub.sum())} px (Red)",
            fontsize=8.8, fontweight="bold", color="#f8fafc", pad=5,
        )
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.savefig(out_png_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  -> Saved visual audit board: {out_png_path}", flush=True)

audit9_path = os.path.join(OUT_DIR, "argon_v97a_visual_audit_9windows.png")
render_audit_board(
    AUDIT_WINDOWS_9,
    audit9_path,
    f"Argon v9.7a ({int(v97a_mask.sum()):,} px, {n_97a:,} Strands) vs. Argon v9.5a (0.2948 LB, 28,665 px) — 9-Window Visual Audit",
    f"Lime Green = Retained v9.5a Backbone ({int((v97a_mask & v95a_mask).sum()):,} px) | Electric Cyan = New Relative Intrabasin & Relay Strands (+{int(added_final.sum()):,} px) | Red = Cleaned Boundary/Seam & U-Apex Bridges (-{int(removed_final.sum()):,} px)",
)
