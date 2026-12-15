"""Topographic & hydrologic trace filters on 10 m (`break_10m.tif`) and 20 m (`elev20_dm.npy`) lidar terrain."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi

from gems_repro.calibration import trace_geometry as TG

STATION, SMOOTH = 50.0, 150.0
OFFSETS = (30.0, 50.0, 80.0, 120.0, 180.0, 260.0)
MIN_SLOPE, RATIO, FACING, SHARE = 0.03, 0.33, 0.5, 0.4
EX0, EY1, ERES = 243350.0, 4508550.0, 20.0
STREAM_CELLS, STREAM_SHARE = 50, 0.4
RUN_MIN_M, RUN_STREAM_CELLS, RUN_GAP = 300.0, 50, 1
CREST_NEAR_M, CREST_TOL_M, CREST_FLANK_M, CREST_REACH_M, CREST_DROP_M, CREST_SHARE = 150.0, 3.0, 300.0, 500.0, 25.0, 0.6
WASH_REACH_M, WASH_MARGIN_M, WASH_STEP_M = 300.0, 2500.0, 20.0
WASH_BELOW_CELLS, WASH_ANY_CELLS, WASH_DROP_M, WASH_SHARE = 1000, 3000, 1.0, 0.5
DRAIN_RUN_M, DRAIN_BEND_DEG, DRAIN_BODY_STATIONS, DRAIN_END_STATIONS, FAULT_LIKE_SHARE = 300.0, 30.0, 20, 2, 0.5

_BREAK_10M_PATH: Path | None = None
_ELEV20_PATH: Path | None = None
_FIELD_DS = None
_ELEV_MMAP = None

try:
    from numba import njit

    @njit(cache=True)
    def _flow_nb(z):
        h, w = z.shape
        n = h * w
        rec = np.full(n, -1, np.int64)
        for r in range(h):
            for c in range(w):
                zc = z[r, c]
                if not (zc == zc):
                    continue
                best, bi = 0.0, -1
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < h and 0 <= cc < w:
                            zn = z[rr, cc]
                            if zn == zn:
                                sl = (zc - zn) / (1.41421356 if (dr != 0 and dc != 0) else 1.0)
                                if sl > best:
                                    best, bi = sl, rr * w + cc
                rec[r * w + c] = bi
        flat = z.ravel()
        order = np.argsort(flat)
        acc = np.ones(n, np.float32)
        for k in range(n - 1, -1, -1):
            i = order[k]
            if flat[i] == flat[i]:
                j = rec[i]
                if j >= 0:
                    acc[j] += acc[i]
        return acc.reshape(h, w), rec
except Exception:
    _flow_nb = None


def configure_terrain_paths(break_10m_tif: str | os.PathLike, elev20_npy: str | os.PathLike) -> None:
    global _BREAK_10M_PATH, _ELEV20_PATH, _FIELD_DS, _ELEV_MMAP
    bp, ep = Path(break_10m_tif).resolve(), Path(elev20_npy).resolve()
    if bp != _BREAK_10M_PATH:
        if _FIELD_DS is not None:
            _FIELD_DS.close()
        _FIELD_DS = None
        _BREAK_10M_PATH = bp
    if ep != _ELEV20_PATH:
        _ELEV_MMAP = None
        _ELEV20_PATH = ep


def field():
    global _FIELD_DS
    if _FIELD_DS is None:
        assert _BREAK_10M_PATH is not None, "Call configure_terrain_paths() first"
        _FIELD_DS = rasterio.open(_BREAK_10M_PATH)
    return _FIELD_DS


def elev20():
    global _ELEV_MMAP
    if _ELEV_MMAP is None:
        assert _ELEV20_PATH is not None, "Call configure_terrain_paths() first"
        _ELEV_MMAP = np.load(_ELEV20_PATH, mmap_mode="r")
    return _ELEV_MMAP


def _flow(z: np.ndarray):
    return _flow_nb(np.ascontiguousarray(z, dtype=np.float32))


def stations(pts) -> np.ndarray:
    p = np.asarray(pts, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return np.zeros((0, 3))
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    nx, ny = -ty / n, tx / n
    F = field()
    tr = F.transform
    pad = max(OFFSETS) + 20
    c0, r0 = int((x.min() - pad - tr.c) / tr.a), int((tr.f - (y.max() + pad)) / -tr.e)
    c1, r1 = int((x.max() + pad - tr.c) / tr.a) + 2, int((tr.f - (y.min() - pad)) / -tr.e) + 2
    win = F.read([3, 4], window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=-32768)
    slope, updir = win[0].astype("float32") / 1e3, np.radians(win[1].astype("float32") / 10.0)
    bad = (win[0] == -32768) | (win[1] == -32768)
    ue, un = np.sin(updir), np.cos(updir)

    def at_px(xx, yy):
        cc = np.clip(((xx - tr.c) / tr.a).astype(int) - c0, 0, slope.shape[1] - 1)
        rr = np.clip(((tr.f - yy) / -tr.e).astype(int) - r0, 0, slope.shape[0] - 1)
        return slope[rr, cc], ue[rr, cc], un[rr, cc], bad[rr, cc]

    valley, ridge, seen = np.zeros(len(q), bool), np.zeros(len(q), bool), np.zeros(len(q), bool)
    done = np.zeros(len(q), bool)
    for k in OFFSETS:
        sl, el, nl, bl = at_px(x - k * nx, y - k * ny)
        sr, er, nr, br = at_px(x + k * nx, y + k * ny)
        ok = ~bl & ~br
        seen |= ok
        ol, orr = -(el * nx + nl * ny), er * nx + nr * ny
        with np.errstate(all="ignore"):
            similar = (np.minimum(sl, sr) >= MIN_SLOPE) & (np.minimum(sl, sr) >= RATIO * np.maximum(sl, sr))
        v = ok & similar & (ol >= FACING) & (orr >= FACING)
        r = ok & similar & (ol <= -FACING) & (orr <= -FACING)
        valley |= v & ~done
        ridge |= r & ~done & ~v
        done |= v | r
    return np.stack([valley, ridge, seen], axis=1).astype(float)


def measures(pts) -> dict:
    S = stations(pts)
    ok = S[:, 2] > 0 if len(S) else np.zeros(0, bool)
    if ok.sum() < 4:
        return {"stations": int(ok.sum()), "valley": np.nan, "ridge": np.nan}
    return {"stations": int(ok.sum()), "valley": float(S[ok, 0].mean()), "ridge": float(S[ok, 1].mean())}


def follows(m: dict, share: float = SHARE) -> str:
    if not np.isfinite(m["valley"]):
        return ""
    if m["valley"] >= share and m["valley"] >= m["ridge"]:
        return "valley"
    if m["ridge"] >= share:
        return "ridge"
    return ""


def stream_stations(x, y, tx, ty):
    out = (None, None)
    if _flow_nb is None:
        return out
    E = elev20()
    m = 600.0
    c0, c1 = int((x.min() - m - EX0) / ERES), int((x.max() + m - EX0) / ERES) + 1
    r0, r1 = int((EY1 - y.max() - m) / ERES), int((EY1 - y.min() + m) / ERES) + 1
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, E.shape[0]), min(c1, E.shape[1])
    if r1 - r0 < 8 or c1 - c0 < 8:
        return out
    z = np.asarray(E[r0:r1, c0:c1]).astype("float32") * 0.1
    bad = z == 0
    if bad.mean() > 0.5:
        return out
    zf = np.where(bad, np.nan, z)
    fill = np.where(bad, np.nanmedian(zf), z)
    zs = ndi.gaussian_filter(fill, 1.0)
    zs[bad] = np.nan
    acc, rec = _flow(zs)
    h, w = zs.shape
    rec = rec.reshape(h, w)
    rr_, cc_ = np.divmod(np.where(rec >= 0, rec, 0), w)
    ii, jj = np.indices((h, w))
    fe, fn = (cc_ - jj).astype("float32"), -(rr_ - ii).astype("float32")
    fl = np.maximum(np.hypot(fe, fn), 1e-6)
    fe, fn = fe / fl, fn / fl
    nx, ny = -ty, tx
    best = np.zeros(len(x), np.float32)
    for k in (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0):
        ci = np.clip(((x + k * nx - EX0) / ERES).astype(int) - c0, 0, w - 1)
        ri = np.clip(((EY1 - (y + k * ny)) / ERES).astype(int) - r0, 0, h - 1)
        along = np.abs(fe[ri, ci] * tx + fn[ri, ci] * ty) >= 0.87
        a_ = np.where(along & (rec[ri, ci] >= 0), acc[ri, ci], 0.0)
        best = np.maximum(best, a_)
    ok = ~bad[np.clip(((EY1 - y) / ERES).astype(int) - r0, 0, h - 1), np.clip(((x - EX0) / ERES).astype(int) - c0, 0, w - 1)]
    return best, ok


def stream_shares(x, y, tx, ty) -> dict:
    out = {"stream50": np.nan, "stream200": np.nan, "stream1000": np.nan}
    best, ok = stream_stations(x, y, tx, ty)
    if best is not None and ok.sum() >= 4:
        for n_ in (50, 200, 1000):
            out[f"stream{n_}"] = float(np.mean(best[ok] >= n_))
    return out


def stream_follow(pts) -> dict:
    p = np.asarray(pts, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return {"stream50": np.nan, "stream200": np.nan, "stream1000": np.nan}
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    return stream_shares(x, y, tx / n, ty / n)


def follows_stream(m: dict) -> bool:
    v = m.get(f"stream{STREAM_CELLS}", np.nan)
    return bool(np.isfinite(v) and v >= STREAM_SHARE)


def drainage_runs(pts, min_m: float = RUN_MIN_M, stream_cells: int = RUN_STREAM_CELLS, gap: int = RUN_GAP):
    p = np.asarray(pts, float)
    if len(p) < 2:
        return [], np.zeros((0, 3), bool)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return [], np.zeros((0, 3), bool)
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    S = stations(p)
    valley, seen = S[:, 0] > 0, S[:, 2] > 0
    best, ok = stream_stations(x, y, tx / n, ty / n)
    stream = (best >= stream_cells) & ok if best is not None else np.zeros(len(q), bool)
    if best is not None:
        seen = seen | ok
    on = valley | stream
    runs, i, m = [], 0, len(on)
    while i < m:
        if on[i]:
            j = last = i
            while j + 1 < m and (on[j + 1] or (j + 1 - last) <= gap):
                j += 1
                if on[j]:
                    last = j
            if (last - i) * STATION >= min_m:
                runs.append((float(q[i]), float(q[last])))
            i = last + 1
        else:
            i += 1
    return runs, np.stack([valley, stream, seen], axis=1)


def cross_profiles(pts, reach: float = 600.0):
    u = np.arange(-reach, reach + 1e-6, ERES)
    p = np.asarray(pts, float)
    if len(p) < 2:
        return np.zeros((0, len(u)), "float32"), u
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return np.zeros((0, len(u)), "float32"), u
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    nx, ny = -ty / n, tx / n
    X, Y = x[:, None] + u[None, :] * nx[:, None], y[:, None] + u[None, :] * ny[:, None]
    E = elev20()
    c0, c1 = int((X.min() - EX0) / ERES) - 3, int((X.max() - EX0) / ERES) + 4
    r0, r1 = int((EY1 - Y.max()) / ERES) - 3, int((EY1 - Y.min()) / ERES) + 4
    a0, b0, a1, b1 = max(r0, 0), max(c0, 0), min(r1, E.shape[0]), min(c1, E.shape[1])
    out = np.full(X.shape, np.nan, "float32")
    if a1 - a0 < 2 or b1 - b0 < 2:
        return out, u
    z = np.asarray(E[a0:a1, b0:b1]).astype("float32") * 0.1
    ok = z > 0
    if not ok.any():
        return out, u
    w = ndi.gaussian_filter(ok.astype("float32"), 1.0)
    zs = ndi.gaussian_filter(np.where(ok, z, 0.0), 1.0) / np.maximum(w, 1e-6)
    zs[~ok] = np.nan
    ri, ci = ((EY1 - Y) / ERES).astype(int) - a0, ((X - EX0) / ERES).astype(int) - b0
    inside = (ri >= 0) & (ri < zs.shape[0]) & (ci >= 0) & (ci < zs.shape[1])
    out[inside] = zs[ri[inside], ci[inside]]
    return out, u


def crest_stations(pts, near: float = CREST_NEAR_M, tol: float = CREST_TOL_M, flank: float = CREST_FLANK_M, reach: float = CREST_REACH_M, drop: float = CREST_DROP_M):
    P, u = cross_profiles(pts, reach=reach)
    if not len(P):
        return np.zeros(0, bool), np.zeros(0, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        top_near = np.nanmax(P[:, np.abs(u) <= near], axis=1)
        top_all = np.nanmax(P, axis=1)
        left, right = P[:, u <= -flank], P[:, u >= flank]
        valid = np.isfinite(top_near) & (np.isfinite(left).mean(axis=1) >= 0.5) & (np.isfinite(right).mean(axis=1) >= 0.5)
        on = valid & (top_near >= top_all - tol) & (top_near - np.nanmax(left, axis=1) >= drop) & (top_near - np.nanmax(right, axis=1) >= drop)
    return on, valid


def mountain_crest(pts, **kw) -> dict:
    on, valid = crest_stations(pts, **kw)
    n = int(valid.sum())
    return {"stations": n, "crest": float(on[valid].mean()) if n >= 4 else np.nan}


def on_mountain_crest(m: dict, share: float = CREST_SHARE) -> bool:
    return bool(np.isfinite(m["crest"]) and m["crest"] >= share)


def features(pts) -> dict:
    g = TG.measures(pts)
    out = {
        "km": g["km"], "straight": g["straight"], "reversal": g["reversal"],
        "valley": np.nan, "ridge": np.nan, "fall": np.nan, "contour": np.nan, "align": np.nan,
        "f_med": np.nan, "f_share": np.nan, "slope_med": np.nan, "steep_both": np.nan,
        "one_sided": np.nan, "flat": np.nan, "stream50": np.nan, "stream200": np.nan, "stream1000": np.nan,
    }
    p = np.asarray(pts, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return out
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    tx, ty = tx / n, ty / n
    nx, ny = -ty, tx
    F = field()
    tr = F.transform
    pad = max(OFFSETS) + 20
    c0, r0 = int((x.min() - pad - tr.c) / tr.a), int((tr.f - (y.max() + pad)) / -tr.e)
    c1, r1 = int((x.max() + pad - tr.c) / tr.a) + 2, int((tr.f - (y.min() - pad)) / -tr.e) + 2
    win = F.read([1, 2, 3, 4], window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=-32768)
    bad = (win[2] == -32768) | (win[3] == -32768)
    brk = np.maximum(win[0].astype("float32") / 1e5 * 20.0, win[1].astype("float32") / 1e5 * 60.0)
    slope, ang = win[2].astype("float32") / 1e3, np.radians(win[3].astype("float32") / 10.0)
    ue, un = np.sin(ang), np.cos(ang)

    def px(k):
        xx, yy = x + k * nx, y + k * ny
        cc = np.clip(((xx - tr.c) / tr.a).astype(int) - c0, 0, slope.shape[1] - 1)
        rr = np.clip(((tr.f - yy) / -tr.e).astype(int) - r0, 0, slope.shape[0] - 1)
        return rr, cc

    r_, c_ = px(0.0)
    ok = ~bad[r_, c_]
    if ok.sum() < 4:
        return out
    S = stations(pts)
    seen = S[:, 2] > 0
    if seen.sum() >= 4:
        out["valley"], out["ridge"] = float(S[seen, 0].mean()), float(S[seen, 1].mean())
    ge, gn, bmax = np.zeros(len(q)), np.zeros(len(q)), np.full(len(q), -9.0)
    for k in (-80.0, -40.0, 0.0, 40.0, 80.0):
        rr, cc = px(k)
        ge += slope[rr, cc] * ue[rr, cc]
        gn += slope[rr, cc] * un[rr, cc]
    for k in (-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0):
        rr, cc = px(k)
        bmax = np.maximum(bmax, np.where(bad[rr, cc], -9.0, brk[rr, cc]))
    gm = np.hypot(ge, gn) / 5.0
    with np.errstate(all="ignore"):
        al = np.abs(tx * ge + ty * gn) / np.maximum(np.hypot(ge, gn), 1e-9)
    sl = ok & (gm >= 0.02)
    if sl.sum() >= 3:
        out["fall"], out["contour"], out["align"] = float(np.mean(al[sl] >= 0.87)), float(np.mean(al[sl] <= 0.5)), float(al[sl].mean())
    else:
        out["fall"], out["contour"], out["align"] = 0.0, 0.0, 0.5
    out["f_med"], out["f_share"] = float(np.median(bmax[ok])), float(np.mean(bmax[ok] >= 0.05))
    out["slope_med"] = float(np.median(slope[r_, c_][ok]))
    rl, cl = px(-80.0)
    rr2, cr2 = px(80.0)
    s_l, s_r = slope[rl, cl], slope[rr2, cr2]
    o_l, o_r = -(ue[rl, cl] * nx + un[rl, cl] * ny), ue[rr2, cr2] * nx + un[rr2, cr2] * ny
    out["steep_both"] = float(np.median(np.minimum(s_l, s_r)[ok]))
    out["one_sided"] = float(np.mean((((o_l >= 0.5) & (o_r <= -0.5)) | ((o_l <= -0.5) & (o_r >= 0.5)))[ok]))
    out["flat"] = float(np.mean((np.maximum.reduce([s_l, s_r, slope[r_, c_]]) < 0.02)[ok]))
    out.update(stream_shares(x, y, tx, ty))
    return out


def wash_stations(pts, reach: float = WASH_REACH_M, margin: float = WASH_MARGIN_M):
    none = (np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, bool))
    if _flow_nb is None:
        return none
    p = np.asarray(pts, float)
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(d)]
    L = s[-1]
    if L < 2 * STATION:
        return none
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    tx, ty = tx / n, ty / n
    nx, ny = -ty, tx
    E = elev20()
    c0, c1 = int((x.min() - margin - EX0) / ERES), int((x.max() + margin - EX0) / ERES) + 1
    r0, r1 = int((EY1 - y.max() - margin) / ERES), int((EY1 - y.min() + margin) / ERES) + 1
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, E.shape[0]), min(c1, E.shape[1])
    if r1 - r0 < 8 or c1 - c0 < 8:
        return none
    z = np.asarray(E[r0:r1, c0:c1]).astype("float32") * 0.1
    bad = z == 0
    if bad.mean() > 0.7:
        return none
    fill = np.where(bad, np.nanmedian(np.where(bad, np.nan, z)), z)
    zs = ndi.gaussian_filter(fill, 1.0)
    zs[bad] = np.nan
    acc, rec = _flow(zs)
    h, w = zs.shape
    rec = rec.reshape(h, w)
    rr_, cc_ = np.divmod(np.where(rec >= 0, rec, 0), w)
    ii, jj = np.indices((h, w))
    fe, fn = (cc_ - jj).astype("float32"), -(rr_ - ii).astype("float32")
    fl = np.maximum(np.hypot(fe, fn), 1e-6)
    fe, fn = fe / fl, fn / fl
    cell = lambda xx, yy: (np.clip(((EY1 - yy) / ERES).astype(int) - r0, 0, h - 1), np.clip(((xx - EX0) / ERES).astype(int) - c0, 0, w - 1))
    r_s, c_s = cell(x, y)
    ok = ~bad[r_s, c_s]
    z_s = zs[r_s, c_s]
    best, below = np.zeros(len(x), np.float32), np.zeros(len(x), np.float32)
    for k in np.arange(-reach, reach + 1e-6, WASH_STEP_M):
        ri, ci = cell(x + k * nx, y + k * ny)
        along = (np.abs(fe[ri, ci] * tx + fn[ri, ci] * ty) >= 0.87) & (rec[ri, ci] >= 0)
        best = np.maximum(best, np.where(along, acc[ri, ci], 0.0))
        with np.errstate(invalid="ignore"):
            low = along & (zs[ri, ci] <= z_s - WASH_DROP_M)
        below = np.maximum(below, np.where(low, acc[ri, ci], 0.0))
    return best, below, ok


def wash_bank(pts, **kw) -> dict:
    best, below, ok = wash_stations(pts, **kw)
    n = int(ok.sum()) if len(ok) else 0
    if n < 4:
        return {"stations": n, "beside": np.nan, "below": np.nan}
    return {"stations": n, "beside": float(np.mean(best[ok] >= WASH_ANY_CELLS)), "below": float(np.mean(below[ok] >= WASH_BELOW_CELLS))}


def on_wash_bank(m: dict, share: float = WASH_SHARE) -> bool:
    return bool((np.isfinite(m["beside"]) and m["beside"] >= share) or (np.isfinite(m["below"]) and m["below"] >= share))


def drainage_stations(pts):
    p = np.asarray(pts, float)
    if len(p) < 2:
        return None
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    L = s[-1]
    if L < 2 * STATION:
        return None
    q = np.arange(0.0, L + 1e-6, STATION)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - SMOOTH, 0, L))
    xb, yb = at(np.clip(q + SMOOTH, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    best, below, ok = wash_stations(p)
    if len(ok) != len(x):
        return None
    wash = ((best >= WASH_ANY_CELLS) | (below >= WASH_BELOW_CELLS)) & ok
    _, S = drainage_runs(p)
    other = np.zeros(len(x), bool)
    if len(S):
        m = min(len(x), len(S))
        other[:m] = (S[:m, 0] | S[:m, 1]) & (S[:m, 2] | ok[:m])
    return {"x": x, "y": y, "tx": tx / n, "ty": ty / n, "lidar": ok, "wash": wash, "drain": wash | other}


def _axis(tx, ty) -> float:
    a = np.arctan2(ty, tx)
    return 0.5 * np.arctan2(np.sin(2 * a).mean(), np.cos(2 * a).mean())


def drainage_cut(pts, fault_like=None, share: float = WASH_SHARE, run_m: float = DRAIN_RUN_M, bend_deg: float = DRAIN_BEND_DEG, st=None):
    st = drainage_stations(pts) if st is None else st
    info = {"whole": False, "ends": [], "kept_as_fault_like": 0}
    if st is None or st["lidar"].sum() < 4:
        return np.zeros(0 if st is None else len(st["x"]), bool), info
    n = len(st["x"])
    like = np.zeros(n, bool) if fault_like is None else np.asarray(fault_like(st["x"], st["y"]), bool)
    cut = np.zeros(n, bool)
    if st["wash"][st["lidar"]].mean() >= share:
        if like.mean() >= FAULT_LIKE_SHARE:
            info["kept_as_fault_like"] += 1
            return cut, info
        info["whole"] = True
        return np.ones(n, bool), info
    flag, i = st["drain"], 0
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = last = i
        while j + 1 < n and (flag[j + 1] or (j + 1 - last) <= 1):
            j += 1
            if flag[j]:
                last = j
        a, b, i = i, last, last + 1
        at_start, at_end = a <= DRAIN_END_STATIONS, b >= n - 1 - DRAIN_END_STATIONS
        if (b - a) * STATION < run_m or not (at_start or at_end):
            continue
        lo, hi = (b + 1, min(n, b + 1 + DRAIN_BODY_STATIONS)) if at_start else (max(0, a - DRAIN_BODY_STATIONS), a)
        if hi - lo < 6:
            continue
        d = np.degrees(abs(_axis(st["tx"][a:b + 1], st["ty"][a:b + 1]) - _axis(st["tx"][lo:hi], st["ty"][lo:hi]))) % 180
        bend = min(d, 180 - d)
        if bend < bend_deg:
            continue
        if like[a:b + 1].mean() >= FAULT_LIKE_SHARE:
            info["kept_as_fault_like"] += 1
            continue
        a, b = (0, b) if at_start else (a, n - 1)
        cut[a:b + 1] = True
        info["ends"].append((int(a), int(b), round(float(bend), 1)))
    return cut, info
