"""Pure-Python end-to-end deterministic builder for the code-only base and placement chain (`127 -> 188 -> 191 -> 201/202/203`).

Eliminates all intermediate submission `.tif` dependencies (`127..210`): every step is computed directly
in memory from the base proposal layers, raw external vectors, multi-scale terrain arrays, and out-of-fold
neural model predictions.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line

from gems_repro.calibration import trace_geometry as TG
from gems_repro.calibration import trace_terrain as TT
from gems_repro.config import DataPaths
from gems_repro.io_utils import read_mask
from gems_repro.proposals.strand_pool import centre_line, dash_every, dash_tier_map, render_shifted_strands

warnings.filterwarnings("ignore")

LIMITED_RULES = ("valley", "ridge", "stream", "edge")
FAVOURABILITY_POOL_SOURCES = {"chains", "p5_loose", "p5v2", "humanstyle_dense", "humanstyle_v1"}


def apply_change(base: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Algebraic change stacking (`apply_change.py`): `(base & ~(before & ~after)) | (after & ~before)`."""
    return (base & ~(before & ~after)) | (after & ~before)


def _strand_ends(rr: np.ndarray, cc: np.ndarray, window: float = 6.0) -> list[tuple[int, int, float, float]]:
    a, b = rr - rr.mean(), cc - cc.mean()
    _, v = np.linalg.eigh(np.array([[np.mean(a * a), np.mean(a * b)], [np.mean(a * b), np.mean(b * b)]]) + 1e-9 * np.eye(2))
    proj = a * v[0, 1] + b * v[1, 1]
    out = []
    for i in (int(np.argmin(proj)), int(np.argmax(proj))):
        near = (rr - rr[i]) ** 2 + (cc - cc[i]) ** 2 <= window ** 2
        if near.sum() < 3:
            near = np.ones(rr.size, bool)
        pa, pb = rr[near] - rr[near].mean(), cc[near] - cc[near].mean()
        _, v2 = np.linalg.eigh(np.array([[np.mean(pa * pa), np.mean(pa * pb)], [np.mean(pa * pb), np.mean(pb * pb)]]) + 1e-9 * np.eye(2))
        t = v2[:, 1]
        if (rr[i] - rr[near].mean()) * t[0] + (cc[i] - cc[near].mean()) * t[1] < 0:
            t = -t
        out.append((int(rr[i]), int(cc[i]), float(t[0]), float(t[1])))
    return out


def build_strong_tier_extensions(
    v97a_strands: list[dict],
    tiers_map: dict[str, str],
    valid: np.ndarray,
    known: np.ndarray,
    dk: np.ndarray,
    k_cells: int = 5,
    dead_zone: float = 10.0,
    min_strand: int = 5,
) -> np.ndarray:
    """Reproduce `build_extension_probe.py --k 5 --tier agree`."""
    H, W = valid.shape
    sid = np.zeros((H, W), np.int32)
    base = np.zeros((H, W), bool)
    for j, s in enumerate(v97a_strands, start=1):
        sid[s["rows"], s["cols"]] = j
        base[s["rows"], s["cols"]] = True

    ext = np.zeros((H, W), bool)
    for j, s in enumerate(v97a_strands, start=1):
        if tiers_map[s["id"]] != "agree":
            continue
        rr, cc = np.asarray(s["rows"]), np.asarray(s["cols"])
        if rr.size < min_strand:
            continue
        for r0, c0, tr_, tc_ in _strand_ends(rr, cc, 6.0):
            lr, lc = draw_line(r0, c0, int(round(r0 + k_cells * tr_)), int(round(c0 + k_cells * tc_)))
            for r, c in zip(lr[1:].tolist(), lc[1:].tolist()):
                if not (0 <= r < H and 0 <= c < W) or not valid[r, c] or dk[r, c] <= dead_zone:
                    break
                nb = sid[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
                if ((nb > 0) & (nb != j)).any():
                    break
                if sid[r, c] == j or (((rr - r) ** 2 + (cc - c) ** 2 <= 2) & ((rr - r0) ** 2 + (cc - c0) ** 2 > 8)).any():
                    break
                ext[r, c] = True
                sid[r, c] = j
    return (base | ext) & valid & ~known


def run_offflat_candidate(
    base: np.ndarray,
    lines: np.ndarray,
    flat: np.ndarray,
    known: np.ndarray,
    valid: np.ndarray,
    tr,
    *,
    min_gap: float = 3.0,
    dead_zone: float = 4.5,
    min_piece: int = 5,
    without_trace_rules: bool = False,
    allow_flat: bool = False,
    dk: np.ndarray | None = None,
) -> np.ndarray:
    """Reproduce `build_offflat_candidate.py` directly in memory."""
    scored = valid & ~known
    base_s = base & scored
    lines_s = lines & scored
    flat_m = np.zeros_like(flat) if allow_flat else flat
    far_known = (dk if dk is not None else ndi.distance_transform_edt(~known)) > dead_zone
    far_base = ndi.distance_transform_edt(~base_s) > min_gap
    new = lines_s & far_known & far_base & ~flat_m

    lab, _ = ndi.label(new, np.ones((3, 3), dtype=bool))
    keep = np.zeros_like(new)
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == k)
        if rr.size < min_piece:
            continue
        rr, cc = rr + sl[0].start, cc + sl[1].start
        if without_trace_rules:
            keep[rr, cc] = True
            continue
        path = centre_line(rr, cc).astype(int)
        pts = [[tr.c + (c + 0.5) * tr.a, tr.f + (r + 0.5) * tr.e] for r, c in path]
        if TG.runs_along_edge(TG.along_edge(pts), lidar_line=True):
            continue
        if TG.circles_back(TG.measures(pts)):
            continue
        if TT.follows(TT.measures(pts)):
            continue
        if TT.follows_stream(TT.stream_follow(pts)):
            continue
        if TT.on_mountain_crest(TT.mountain_crest(pts)):
            continue
        keep[rr, cc] = True

    d = dash_tier_map(keep, 3) & ~base_s
    return (base_s | d) & scored


def trim_tips_and_bends(
    base: np.ndarray,
    segs: list[dict],
    cells_npz,
    tr,
    scored: np.ndarray,
    *,
    max_turn: float = TG.TIP_TURN_MAX,
    max_bend: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce `trim_trace_tips.py` returning `(trimmed_map, cut_mask)`."""
    base_s = base & scored
    H, W = base_s.shape
    where = {i: k for k, i in enumerate(cells_npz["ids"].tolist())}

    def cells(sid):
        k = where[sid]
        rr = cells_npz["rows"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        cc = cells_npz["cols"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        return rr[ok], cc[ok]

    def split(s, k0, k1):
        rr, cc = cells(s["id"])
        p = np.asarray(s["pts"], float)
        x, y = tr.c + (cc + 0.5) * tr.a, tr.f + (rr + 0.5) * tr.e
        near = np.argmin((x[:, None] - p[None, :, 0]) ** 2 + (y[:, None] - p[None, :, 1]) ** 2, axis=1)
        tip = (near < k0) | (near > k1)
        return (rr[~tip], cc[~tip]), (rr[tip], cc[tip])

    ext = [s for s in segs if s["src"] == "ex" and s["id"] in where]
    keep_cells = np.zeros_like(base_s)
    tip_cells = np.zeros_like(base_s)
    attached = set()
    trims = {}

    for s in segs:
        if s["id"] not in where or s["src"] == "ex":
            continue
        rr, cc = cells(s["id"])
        if not base_s[rr, cc].any():
            continue
        n = len(s["pts"])
        k0, k1 = TG.tip_trim(s["pts"], max_turn=max_turn)
        if max_bend is not None and k1 - k0 >= 2:
            b0, b1 = TG.bend_trim(s["pts"][k0:k1 + 1], max_bend=max_bend)
            k0, k1 = k0 + b0, k0 + b1
        trims[s["id"]] = (k0, k1)
        if k0 == 0 and k1 == n - 1:
            continue
        _, (tr_, tc_) = split(s, k0, k1)
        tip_cells[tr_, tc_] = True
        ends = ([np.asarray(s["pts"][0], float)] if k0 > 0 else []) + ([np.asarray(s["pts"][-1], float)] if k1 < n - 1 else [])
        if s["src"] == "st":
            for e in ext:
                q = np.asarray(e["pts"], float)[[0, -1]]
                if any(np.hypot(*(q - pt).T).min() <= 150.0 for pt in ends):
                    er, ec = cells(e["id"])
                    if base_s[er, ec].any():
                        tip_cells[er, ec] = True
                        attached.add(e["id"])

    for s in segs:
        if s["id"] not in where or s["id"] in attached:
            continue
        rr, cc = cells(s["id"])
        if not base_s[rr, cc].any():
            continue
        if s["id"] in trims and trims[s["id"]] != (0, len(s["pts"]) - 1):
            (kr, kc), _ = split(s, *trims[s["id"]])
            keep_cells[kr, kc] = True
        else:
            keep_cells[rr, cc] = True

    cut = base_s & tip_cells & ~keep_cells
    return base_s & ~cut, cut


def compute_drainage_part(
    base: np.ndarray,
    segs: list[dict],
    cells_npz,
    l4_t1_lines: np.ndarray,
    tr,
    scored: np.ndarray,
) -> np.ndarray:
    """Reproduce `build_drainage_part.py` (`part_what_a_drainage_takes.tif`)."""
    base_s = base & scored
    H, W = base_s.shape
    pos = {i: k for k, i in enumerate(cells_npz["ids"].tolist())}
    near = ndi.distance_transform_edt(~l4_t1_lines) <= 3.0
    fault_like = lambda x, y: near[np.clip(((tr.f - y) / -tr.e).astype(int), 0, H - 1), np.clip(((x - tr.c) / tr.a).astype(int), 0, W - 1)]

    part = np.zeros_like(base_s)
    for s in segs:
        if s["src"] == "rd":
            continue
        k = pos.get(s["id"])
        if k is None:
            continue
        rr = cells_npz["rows"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        cc = cells_npz["cols"][cells_npz["start"][k]:cells_npz["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        on = base_s[rr, cc]
        if not on.any():
            continue
        st = TT.drainage_stations(s["pts"])
        if st is None or st["lidar"].sum() < 4:
            continue
        cut, _ = TT.drainage_cut(s["pts"], fault_like=fault_like, st=st)
        if not cut.any():
            continue
        xy = np.c_[tr.c + (cc + 0.5) * tr.a, tr.f + (rr + 0.5) * tr.e]
        cm = cut[cKDTree(np.c_[st["x"], st["y"]]).query(xy)[1]]
        take = on & cm
        part[rr[take], cc[take]] = True
    return part & base_s


def place_strands_on_model_line(
    base: np.ndarray,
    lines: np.ndarray,
    strands_dict: dict[str, dict],
    rates_df: pd.DataFrame,
    scs_all: np.ndarray,
    others_mask: np.ndarray,
    flat_mask: np.ndarray,
    scored: np.ndarray,
    *,
    styles: tuple[str, ...] = ("1 in 3", "1 in 2", "solid"),
    not_covered_by: np.ndarray | None = None,
    min_cover: float = 0.5,
    within: float = 3.0,
    min_close: float = 0.0,
    max_close: float = 9.0,
    runs: int = 0,
    run_close: float = 0.7,
    already_placed: list[tuple[set[str], np.ndarray]] | None = None,
    keep_strand_line: bool = False,
) -> tuple[np.ndarray, set[str]]:
    """Reproduce `place_strands_on_model_line.py --flags none` returning `(placed_map, taken_strand_ids)`."""
    base_s = base & scored
    allowed = scored & ~flat_mask
    dM = ndi.distance_transform_edt(~lines)
    dM0 = ndi.distance_transform_edt(~not_covered_by) if not_covered_by is not None else None

    ids = list(rates_df.index)
    H, W = base_s.shape
    lab = np.zeros((H, W), np.int32)
    for k, i in enumerate(ids, 1):
        lab[strands_dict[i]["rows"], strands_dict[i]["cols"]] = k
    thin = lab > 0
    dist, (ir, ic) = ndi.distance_transform_edt(~thin, return_indices=True)
    own = np.where(dist <= 2.5, lab[ir, ic], 0)
    cnt = np.bincount(own[base_s & ~others_mask].ravel(), minlength=len(ids) + 1)
    pad = int(np.ceil(within)) + 3

    placed = np.zeros_like(base_s)
    if already_placed:
        for taken_ids, prev_lines in already_placed:
            dL = ndi.distance_transform_edt(~prev_lines)
            for i in taken_ids:
                rr, cc = np.asarray(strands_dict[i]["rows"]), np.asarray(strands_dict[i]["cols"])
                near = dL[rr, cc] <= within
                placed[rr[near], cc[near]] = True

    remove = np.zeros_like(base_s)
    add = np.zeros_like(base_s)
    taken_set: set[str] = set()

    for k, i in enumerate(ids, 1):
        rr, cc = np.asarray(strands_dict[i]["rows"]), np.asarray(strands_dict[i]["cols"])
        cover = float((dM[rr, cc] <= within).mean())
        if cover < min_cover:
            continue
        if dM0 is not None and float((dM0[rr, cc] <= within).mean()) >= min_cover:
            continue
        dens = cnt[k] / rr.size
        kind = "none" if cnt[k] == 0 else "1 in 3" if dens < 0.42 else "1 in 2" if dens < 0.75 else "solid" if dens < 1.5 else "two wide"
        r0, r1, c0, c1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc.min() - pad, 0), min(cc.max() + pad + 1, W)
        sl = (slice(r0, r1), slice(c0, c1))
        cellm = np.zeros((r1 - r0, c1 - c0), bool)
        cellm[rr - r0, cc - c0] = True
        dk_loc, (jr, jc) = ndi.distance_transform_edt(~cellm, return_indices=True)
        beside = lines[sl] & (dk_loc <= within)
        close = float((dk_loc[beside] < 1.5).mean()) if beside.any() else 0.0
        if kind not in styles or close < min_close or close >= max_close:
            continue

        mine = base_s[sl] & (own[sl] == k) & ~others_mask[sl]
        if kind == "two wide":
            mine &= dist[sl] <= 2.0
        else:
            mine &= (thin[sl] | scs_all[sl]) & (dist[sl] <= 1.5)
        live = ndi.binary_dilation(mine, np.ones((3, 3), bool)) & cellm & ~placed[sl]

        if runs > 0:
            path = centre_line(rr.tolist(), cc.tolist()).astype(int)
            pr, pc = path[:, 0] - r0, path[:, 1] - c0
            cand = live[pr, pc] & (dM[path[:, 0], path[:, 1]] <= within)
            owned = base_s[sl] & (own[sl] == k) & ~others_mask[sl]
            rep = np.zeros_like(cellm)
            j, n_path = 0, len(cand)
            while j < n_path:
                if not cand[j]:
                    j += 1
                    continue
                e = j
                while e + 1 < n_path and cand[e + 1]:
                    e += 1
                if e - j + 1 >= runs:
                    run = np.zeros_like(cellm)
                    run[pr[j:e + 1], pc[j:e + 1]] = True
                    b_run = lines[sl] & (dk_loc <= within) & run[jr, jc]
                    c_run = float((dk_loc[b_run] < 1.5).mean()) if b_run.any() else 0.0
                    if run_close <= c_run < max_close and ("two wide" in styles or (owned & run[jr, jc]).sum() < 1.5 * (e - j + 1)):
                        rep |= run
                j = e + 1
            reach = rep
        else:
            rep = live & (dM[sl] <= within)
            reach = live

        if not rep.any():
            continue
        in_k = lines[sl] & (dk_loc <= within) & reach[jr, jc] & allowed[sl]
        out_k = mine & rep[jr, jc]
        if kind == "1 in 3":
            in_k = dash_every(in_k, 3)
        elif kind == "1 in 2":
            in_k = dash_every(in_k, 2)
        if keep_strand_line:
            in_k = in_k | (rep & allowed[sl])
        remove[sl] |= out_k
        add[sl] |= in_k
        taken_set.add(i)

    return ((base_s & ~remove) | add) & scored, taken_set


def build_chain_to_203_and_210_diffs(
    paths: DataPaths,
    known: np.ndarray,
    valid: np.ndarray,
    tr,
    dk: np.ndarray,
    flat_mask: np.ndarray,
    interior_mask: np.ndarray,
    trench_mask: np.ndarray,
    elev_mean_100m: np.ndarray,
    pool_all: list[dict],
    v97a_strands: list[dict],
    flags_df: pd.DataFrame,
    rates_coded_df: pd.DataFrame,
    l4_12k: np.ndarray,
    l4_36k: np.ndarray,
    l4_040: np.ndarray,
    l4_032: np.ndarray,
    loff_12k: np.ndarray,
    nbmg_100m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Rebuild `m188`, `m191`, `m201`, `m202`, `m203`, `come210`, `gone210`, `crest_rule`, `drain_mask`, `shape_mask`.

    Strand geometry is rendered in Python. Proposal-layer rasters already stored in
    `paths.base_layers_dir` (for example `B1_0p3419_base.tif`) are read as staged
    inputs. The intermediate `127`–`210` submission GeoTIFFs are not read.
    """
    scored = valid & ~known
    H, W = known.shape
    strands_dict = {s["id"]: s for s in v97a_strands}
    tiers_df = pd.read_csv(paths.v97a_tiers_csv, dtype={"id": str})
    tiers_map = dict(zip(tiers_df["id"], tiers_df["grp"]))
    fl_idx = flags_df.set_index("id")
    rc_idx = rates_coded_df.set_index("id")

    # 1. Render v9.7a shift/side-centre-side parts directly from elev_mean_100m
    ids_s1_m0 = set(fl_idx.index[(fl_idx.strong == 1) & (fl_idx.model == 0)])
    ids_s1_m1 = set(fl_idx.index[(fl_idx.strong == 1) & (fl_idx.model == 1)])
    ids_s1_all = ids_s1_m0 | ids_s1_m1
    ids_weak = set(fl_idx.index[fl_idx.strong == 0])

    p_s1_m0_scs = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="zigzag", pattern_str="1,0,-1", select_ids=ids_s1_m0)
    p_s1_m1_asis = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="none", select_ids=ids_s1_m1)
    p_s1_m1_up = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="up", select_ids=ids_s1_m1)
    p_s1_m1_scs = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="zigzag", pattern_str="1,0,-1", select_ids=ids_s1_m1)
    p_s1_all_scs = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="zigzag", pattern_str="1,0,-1", select_ids=ids_s1_all)
    p_weak_asis = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="none", select_ids=ids_weak)
    scs_all = render_shifted_strands(v97a_strands, elev_mean_100m, valid, known, side="zigzag", pattern_str="1,0,-1")

    v97a_mask = np.zeros((H, W), bool)
    for s in v97a_strands:
        v97a_mask[s["rows"], s["cols"]] = True
    v97a_mask &= scored

    # 2. Build 101 -> 103 -> 106 -> 111 -> 126 -> 127 from base proposal layers
    bl = paths.base_layers_dir
    B1 = read_mask(bl / "B1_0p3419_base.tif") & scored
    tiered = read_mask(bl / "tiered_agree_solid_rest_dashed.tif") & scored
    with_dashes = read_mask(bl / "tiered_plus_crest_and_scan_dashes_1in3.tif") & scored
    crest_lines = read_mask(bl / "filtered_surface_crest_lines.tif") & scored
    scan_conf = read_mask(bl / "scan_trace_conf_100m.tif") & scored

    m101 = p_s1_m0_scs | p_s1_m1_asis | p_s1_m1_up
    m101 |= dash_tier_map(p_weak_asis & ~m101, 2)
    m101 |= (B1 & ~v97a_mask & ~p_s1_all_scs)
    m101 &= scored

    m103 = (B1 | ((with_dashes & ~tiered) & ~B1)) & scored

    all_sets = (
        read_mask(bl / "v97a_plus_humanstyle_v1_far.tif")
        | read_mask(bl / "best_plus_known_fault_model_lines.tif")
        | read_mask(bl / "best_plus_pool_lidar_proposed_ge_005.tif")
        | read_mask(bl / "best_plus_crest_lines.tif")
        | read_mask(bl / "best_plus_scan_traces_conf23.tif")
    ) & scored

    # build_probe.py add mode (pieces >= 5 px of l4_12k > 3 px from all_sets and > 4.5 px from known)
    cand_106 = l4_12k & scored & (dk > 4.5) & (ndi.distance_transform_edt(~all_sets) > 3.0)
    lab_106, _ = ndi.label(cand_106, np.ones((3, 3), bool))
    keep_106 = np.zeros_like(cand_106)
    for k, sl in enumerate(ndi.find_objects(lab_106), 1):
        sub = lab_106[sl] == k
        if int(sub.sum()) >= 5:
            keep_106[sl] |= sub
    m106 = (B1 | dash_tier_map(keep_106 & ~all_sets & ~B1, 3)) & scored

    ext5 = build_strong_tier_extensions(v97a_strands, tiers_map, valid, known, dk, k_cells=5)
    m111 = (B1 | dash_tier_map(ext5 & ~v97a_mask & ~B1, 3)) & scored

    m126 = (m101 | (m106 & ~B1) | (m111 & ~B1) | (m103 & ~B1)) & scored
    m127 = (m126 & ~flat_mask) & scored

    # 3. Trace masks (136, s2, dash148) from segments_bundle.json & segment_cells.npz
    segs = json.loads(paths.segments_bundle_json.read_text(encoding="utf-8"))["segments"]
    Z = np.load(paths.segment_cells_npz)
    loop_m, terr_m, strm_m, edge_m = (np.zeros((H, W), bool) for _ in range(4))
    for k, s in enumerate(segs):
        rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
        cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        if s.get("loop"):
            loop_m[rr, cc] = True
        aside = s.get("aside", "")
        if aside in ("valley", "ridge"):
            terr_m[rr, cc] = True
        elif aside == "stream":
            strm_m[rr, cc] = True
        elif aside == "edge":
            edge_m[rr, cc] = True

    m136 = m127 & ~(loop_m & scored) & ~(terr_m & scored)
    m136_edge = m136 & ~(edge_m & scored)
    s2 = m136_edge & ~(strm_m & scored)
    m148 = run_offflat_candidate(m136_edge, loff_12k, flat_mask, known, valid, tr, dk=dk)
    dash148 = m148 & ~m136_edge
    before_127_136_148 = m127 | m136 | m148

    # 4. regate_rules.py (12% limit read from coded strand-rate table)
    add_rg, cut_rg = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for k, s in enumerate(segs):
        if s["src"] != "st" or s["id"][3:] not in rc_idx.index:
            continue
        new_r, old_r, aside = float(rc_idx.at[s["id"][3:], "rate"]), float(s["est"]), s.get("aside", "")
        rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
        cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        if aside in LIMITED_RULES and new_r >= 0.12:
            m_loc = np.zeros((H, W), bool); m_loc[rr, cc] = True
            add_rg |= (m127 & m_loc & ~s2)
        elif not aside and old_r >= 0.12 and new_r < 0.12:
            why = TT.follows(TT.measures(s["pts"]))
            if not why and TT.follows_stream(TT.stream_follow(s["pts"])):
                why = "stream"
            if not why and TG.runs_along_edge(TG.along_edge(s["pts"]), lidar_line=False):
                why = "edge"
            if why:
                m_loc = np.zeros((H, W), bool); m_loc[rr, cc] = True
                cut_rg |= (s2 & m_loc)
    s2_regated = ((s2 & ~cut_rg) | add_rg) & scored

    # 5. build_code_only_base.py --rates-a C --rates-b C --start s2_regated
    s6_from_s2, _ = trim_tips_and_bends(s2_regated, segs, Z, tr, scored)
    a0 = (s6_from_s2 | dash148) & scored
    k156 = before_127_136_148 & ~a0

    # a1: redraw_strong_strands.py --max-rate 0.15 --keep-out k156
    allowed_off = scored & ~flat_mask
    ids_list = list(rc_idx.index)
    lab_v = np.zeros((H, W), np.int32)
    for k, sid in enumerate(ids_list, 1):
        lab_v[strands_dict[sid]["rows"], strands_dict[sid]["cols"]] = k
    dist_v, (ir_v, ic_v) = ndi.distance_transform_edt(lab_v == 0, return_indices=True)
    own15 = np.where(dist_v <= 1.5, lab_v[ir_v, ic_v], 0)
    own25 = np.where(dist_v <= 2.5, lab_v[ir_v, ic_v], 0)

    blk_156 = ndi.binary_dilation(k156, np.ones((3, 3), bool)) & ~a0
    scs_a0 = p_s1_m0_scs & a0
    rem_a1, add_a1 = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for sid in rc_idx.index[(rc_idx.strong == 1) & (rc_idx.model == 0) & (rc_idx.rate < 0.15)]:
        k = ids_list.index(sid) + 1
        mine = scs_a0 & (own15 == k)
        if not mine.any():
            continue
        near = ndi.binary_dilation(mine, np.ones((3, 3), bool))
        rr, cc = np.asarray(strands_dict[sid]["rows"]), np.asarray(strands_dict[sid]["cols"])
        keep = centre_line(rr, cc).astype(int)[1::3]
        ok = allowed_off[keep[:, 0], keep[:, 1]] & near[keep[:, 0], keep[:, 1]]
        rem_a1 |= mine
        add_a1[keep[ok, 0], keep[ok, 1]] = True
    a1 = ((a0 & ~rem_a1) | (add_a1 & ~blk_156)) & scored

    # a2: mountain-crest rule computed directly on a1
    crest_rule = np.zeros((H, W), bool)
    for k, s in enumerate(segs):
        if s["src"] == "rd":
            continue
        rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
        cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        on = a1[rr, cc]
        if not on.any():
            continue
        mc = TT.mountain_crest(s["pts"])
        if np.isfinite(mc["crest"]) and TT.on_mountain_crest(mc):
            crest_rule[rr[on], cc[on]] = True
    a2 = a1 & ~crest_rule

    # a3: minus_sources_in_zone --sources ex,hs --zone interior_mask
    claimed_z = np.zeros((H, W), bool)
    rem_a3 = np.zeros((H, W), bool)
    for k, s in enumerate(segs):
        rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
        cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        m_c = a2[rr, cc] & ~claimed_z[rr, cc]
        rr, cc = rr[m_c], cc[m_c]
        claimed_z[rr, cc] = True
        if s["src"] in ("ex", "hs"):
            z_on = interior_mask[rr, cc]
            rem_a3[rr[z_on], cc[z_on]] = True
    a3 = a2 & ~rem_a3

    # a4: redraw_weak_strands --max-rate 0.15 --keep-out k157 --keep-out crest_rule
    k157 = (before_127_136_148 | a0) & ~a1
    blk_a4 = ndi.binary_dilation(k157 | crest_rule, np.ones((3, 3), bool)) & ~a3
    strong_thin = np.zeros((H, W), bool)
    for sid in rc_idx.index[rc_idx.strong == 1]:
        strong_thin[strands_dict[sid]["rows"], strands_dict[sid]["cols"]] = True
    protect_strong = ndi.binary_dilation(strong_thin, np.ones((3, 3), bool))
    rem_a4, add_a4 = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for sid in rc_idx.index[(rc_idx.strong == 0) & (rc_idx.rate < 0.15)]:
        rr, cc = np.asarray(strands_dict[sid]["rows"]), np.asarray(strands_dict[sid]["cols"])
        on = a3[rr, cc] & ~protect_strong[rr, cc]
        if not on.any():
            continue
        rem_a4[rr[on], cc[on]] = True
        keep = centre_line(rr, cc).astype(int)[1::3]
        ok = allowed_off[keep[:, 0], keep[:, 1]] & ~protect_strong[keep[:, 0], keep[:, 1]]
        add_a4[keep[ok, 0], keep[ok, 1]] = True
    a4 = ((a3 & ~rem_a4) | (add_a4 & ~blk_a4)) & scored

    # a5: redraw_two_wide_strands --max-rate 0.31 --keep-out k157 --keep-out crest_rule
    blk_a5 = ndi.binary_dilation(k157 | crest_rule, np.ones((3, 3), bool)) & ~a4
    two_a4 = (p_s1_m1_asis | p_s1_m1_up) & a4
    scs_m1_allow = p_s1_m1_scs & allowed_off
    rem_a5, add_a5 = np.zeros((H, W), bool), np.zeros((H, W), bool)
    for sid in rc_idx.index[(rc_idx.strong == 1) & (rc_idx.model == 1) & (rc_idx.rate < 0.31)]:
        k = ids_list.index(sid) + 1
        mine = two_a4 & (own25 == k)
        if mine.any():
            near = ndi.binary_dilation(mine, np.ones((3, 3), bool))
            rem_a5 |= mine
            add_a5 |= (scs_m1_allow & (own25 == k) & near)
    a5 = ((a4 & ~rem_a5) | (add_a5 & ~blk_a5)) & scored

    # Strip scan_dashes -> 100% code-only base (`coded_fit_base`, 21,522 px)
    scan_dashes = (with_dashes & ~tiered) & scan_conf & ~crest_lines
    coded_fit_base = (a5 & ~scan_dashes) & scored

    # 6. build_placement_chain.py -> m188 + far tranches (36k, 0.40, 0.32)
    others_mask = np.zeros((H, W), bool)
    for k, s in enumerate(segs):
        if s["src"] != "st":
            rr = Z["rows"][Z["start"][k]:Z["start"][k + 1]]
            cc = Z["cols"][Z["start"][k]:Z["start"][k + 1]]
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            others_mask[rr[ok], cc[ok]] = True
    others_mask |= dash148

    map_A, tk_A = place_strands_on_model_line(
        coded_fit_base, l4_12k, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, styles=("1 in 3", "1 in 2", "solid")
    )
    part_tw, tk_tw = place_strands_on_model_line(
        coded_fit_base, l4_12k, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, styles=("two wide",)
    )
    p_36k_close, tk_36c = place_strands_on_model_line(
        coded_fit_base, l4_36k, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_12k, min_close=0.7
    )
    p_36k_far, _ = place_strands_on_model_line(
        coded_fit_base, l4_36k, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_12k, max_close=0.7
    )
    p_040_close, tk_40c = place_strands_on_model_line(
        coded_fit_base, l4_040, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_36k, min_close=0.7
    )
    p_040_far, _ = place_strands_on_model_line(
        coded_fit_base, l4_040, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_36k, max_close=0.7
    )
    p_032_close, tk_32c = place_strands_on_model_line(
        coded_fit_base, l4_032, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_040, min_close=0.7
    )
    p_032_far, _ = place_strands_on_model_line(
        coded_fit_base, l4_032, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, not_covered_by=l4_040, max_close=0.7
    )

    map_B = apply_change(map_A, coded_fit_base, part_tw)
    m188 = map_B
    for p_cl in (p_36k_close, p_040_close, p_032_close):
        m188 = apply_change(m188, coded_fit_base, p_cl)
    m188 &= scored

    # 7. Build 191 (6 parts stacked onto 188: 189 rules, 190 flier, 193 pool agreement, 192 both positions, 36k_far, close_stretches)
    drain_mask = compute_drainage_part(m188, segs, Z, l4_12k, tr, scored)
    _, shape_mask = trim_tips_and_bends(m188, segs, Z, tr, scored, max_turn=60.0, max_bend=90.0)
    m189 = (m188 & ~drain_mask & ~shape_mask) & scored

    # 190: select_long_lines (--min-extent 20) on l4_36k -> run_offflat_candidate on 188
    lab_36, n_36 = ndi.label(l4_36k, np.ones((3, 3), bool))
    ext_36 = np.array([0] + [max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in ndi.find_objects(lab_36, n_36)])
    l4_36k_long = (ext_36 >= 20)[lab_36] & l4_36k
    m190 = run_offflat_candidate(m188, l4_36k_long, flat_mask, known, valid, tr, dk=dk)

    # 193: select_lines_along_pool_strands on 188 -> run_offflat_candidate on 188
    d_188 = ndi.distance_transform_edt(~m188)
    lvl_masks = [l4_12k, l4_36k, l4_040]
    lvl_dms = [ndi.distance_transform_edt(~m) for m in lvl_masks]
    agree_lines = np.zeros((H, W), bool)
    for s in pool_all:
        if s["source"] not in FAVOURABILITY_POOL_SOURCES:
            continue
        rr, cc = np.asarray(s["rows"]), np.asarray(s["cols"])
        if rr.size < 5 or round(float((d_188[rr, cc] <= 1.5).mean()), 3) >= 0.2:
            continue
        for m_lv, dm_lv in zip(lvl_masks, lvl_dms):
            if float((dm_lv[rr, cc] <= 3.0).mean()) < 0.5:
                continue
            r0, r1, c0, c1 = max(rr.min() - 6, 0), min(rr.max() + 7, H), max(cc.min() - 6, 0), min(cc.max() + 7, W)
            sl = (slice(r0, r1), slice(c0, c1))
            cellm = np.zeros((r1 - r0, c1 - c0), bool)
            cellm[rr - r0, cc - c0] = True
            dk_l = ndi.distance_transform_edt(~cellm)
            beside = m_lv[sl] & (dk_l <= 3.0)
            if beside.any() and float((dk_l[beside] < 1.5).mean()) >= 0.7:
                agree_lines[sl] |= beside
            break
    m193 = run_offflat_candidate(m188, agree_lines & scored, flat_mask, known, valid, tr, dk=dk)

    # 192: both positions on two-wide first-tranche strands
    part_tw_both, _ = place_strands_on_model_line(
        coded_fit_base, l4_12k, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored, styles=("two wide",), keep_strand_line=True
    )
    m192 = apply_change(m188, part_tw, part_tw_both) & scored

    # Close stretches >= 6 cells on m188
    already_5 = [
        (tk_A, l4_12k), (tk_tw, l4_12k),
        (tk_36c, l4_36k), (tk_40c, l4_040), (tk_32c, l4_032),
    ]
    m_stretches, _ = place_strands_on_model_line(
        m188, l4_032, strands_dict, rc_idx, scs_all, others_mask, flat_mask, scored,
        min_cover=0.0, runs=6, run_close=0.7, already_placed=already_5,
    )

    m191 = m189
    m191 = apply_change(m191, m188, m190)
    m191 = apply_change(m191, m188, m193)
    m191 = apply_change(m191, m188, m192)
    m191 = apply_change(m191, coded_fit_base, p_36k_far)
    m191 = apply_change(m191, m188, m_stretches)
    m191 &= scored

    # 8. Build 195, 201 (NBMG off-flat dashes), 202, 203, and 210 not-close 0.32 diffs
    m195 = (run_offflat_candidate(m191, l4_36k, flat_mask, known, valid, tr, dk=dk) & ~trench_mask) & scored
    m201 = run_offflat_candidate(m191, nbmg_100m, flat_mask, known, valid, tr, dead_zone=10.0, without_trace_rules=True, dk=dk) & scored
    m202 = apply_change(m191, coded_fit_base, p_040_far) & scored
    m203 = (apply_change(apply_change(m202, m191, m195), m191, m201) & ~trench_mask) & scored

    m_both_nc = apply_change(m202, coded_fit_base, p_032_far) & scored
    m203_plus_032 = (apply_change(m203, m202, m_both_nc) & ~trench_mask) & scored
    nbmg_offflat = (m201 & ~m191) & scored
    come210 = m203_plus_032 & ~m203
    gone210 = (m203 & ~m203_plus_032) & ~nbmg_offflat

    return {
        "m188": m188,
        "m191": m191,
        "m201": m201,
        "m202": m202,
        "m203": m203,
        "come210": come210,
        "gone210": gone210,
        "crest_rule": crest_rule,
        "drain_mask": drain_mask,
        "shape_mask": shape_mask,
    }
