"""Geometric trace filters: straightness/reversal loop detector, contest/lidar edge detector, tip_trim, and bend_trim."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

MIN_KM, STRAIGHT_MAX, REVERSAL_MIN = 0.8, 0.5, 120.0
EDGE_NEAR_M, EDGE_ANGLE, EDGE_SHARE = 300.0, 20.0, 0.5
LIDAR_SOURCES = ("lp", "ll", "rd")
TIP_TURN_MAX, TIP_SIMPLIFY_M = 100.0, 100.0
BEND_MAX, BEND_ARM_M, BEND_MIN_ARM_M = 90.0, 400.0, 300.0

_KNOWN_PATH: Path | None = None
_ELEV20_PATH: Path | None = None
_EDGE_CACHE: dict | None = None


def configure_geometry_paths(known_tif: str | os.PathLike, elev20_npy: str | os.PathLike) -> None:
    global _KNOWN_PATH, _ELEV20_PATH, _EDGE_CACHE
    kp, ep = Path(known_tif).resolve(), Path(elev20_npy).resolve()
    if kp != _KNOWN_PATH or ep != _ELEV20_PATH:
        _KNOWN_PATH, _ELEV20_PATH = kp, ep
        _EDGE_CACHE = None


def _edge_fields() -> dict:
    global _EDGE_CACHE
    if _EDGE_CACHE is None:
        assert _KNOWN_PATH is not None and _ELEV20_PATH is not None, "Call configure_geometry_paths() first"
        with rasterio.open(_KNOWN_PATH) as s:
            ef, tr = s.read(1), s.transform
        inside = ef >= 0
        H, W = ef.shape
        e = np.load(_ELEV20_PATH, mmap_mode="r")
        lid = np.zeros((H, W), bool)
        for r in range(0, H, 373):
            r1 = min(r + 373, H)
            lid[r:r1] = (np.asarray(e[r * 5:r1 * 5]) > 0).reshape(-1, 5, W, 5).mean(axis=(1, 3)) >= 0.5
        out = {"tr": tr, "shape": (H, W)}
        for name, region in (("area", inside), ("lidar", lid)):
            d = ndi.distance_transform_edt(np.pad(region, 1, constant_values=False))[1:-1, 1:-1]
            d_out = ndi.distance_transform_edt(np.pad(~region, 1, constant_values=True))[1:-1, 1:-1]
            sd = np.where(region, d - 0.5, -(d_out - 0.5))
            g = ndi.gaussian_filter(sd.astype("float32"), 1.5)
            gy, gx = np.gradient(g)
            out[name] = (np.abs(sd).astype("float32") * 100.0, gx.astype("float32"), (-gy).astype("float32"))
        _EDGE_CACHE = out
    return _EDGE_CACHE


def along_edge(pts, station: float = 50.0, smooth: float = 150.0) -> dict:
    out = {"area_edge": np.nan, "lidar_edge": np.nan, "area_edge_m": np.nan}
    p = np.asarray(pts, float)
    if len(p) < 2:
        return out
    dd = np.hypot(*np.diff(p, axis=0).T)
    s = np.r_[0.0, np.cumsum(dd)]
    L = s[-1]
    if L < 2 * station:
        return out
    q = np.arange(0.0, L + 1e-6, station)
    at = lambda v: (np.interp(v, s, p[:, 0]), np.interp(v, s, p[:, 1]))
    x, y = at(q)
    xa, ya = at(np.clip(q - smooth, 0, L))
    xb, yb = at(np.clip(q + smooth, 0, L))
    tx, ty = xb - xa, yb - ya
    n = np.maximum(np.hypot(tx, ty), 1e-9)
    tx, ty = tx / n, ty / n
    F = _edge_fields()
    tr, (H, W) = F["tr"], F["shape"]
    r = np.clip(((tr.f - y) / -tr.e).astype(int), 0, H - 1)
    c = np.clip(((x - tr.c) / tr.a).astype(int), 0, W - 1)
    sin_max = np.sin(np.radians(EDGE_ANGLE))
    for name in ("area", "lidar"):
        dist, nx, ny = (f[r, c] for f in F[name])
        nn = np.maximum(np.hypot(nx, ny), 1e-9)
        along = np.abs(tx * nx + ty * ny) / nn <= sin_max
        out[f"{name}_edge"] = float(np.mean((dist <= EDGE_NEAR_M) & along & (nn > 1e-4)))
        if name == "area":
            out["area_edge_m"] = float(np.median(dist))
    return out


def runs_along_edge(m: dict, lidar_line: bool = True, share: float = EDGE_SHARE) -> str:
    if np.isfinite(m["area_edge"]) and m["area_edge"] >= share:
        return "area"
    if lidar_line and np.isfinite(m["lidar_edge"]) and m["lidar_edge"] >= share:
        return "lidar"
    return ""


def measures(pts) -> dict:
    p = np.asarray(pts, float)
    if len(p) < 2:
        return {"km": 0.0, "straight": 1.0, "reversal": 0.0}
    d = np.hypot(*np.diff(p, axis=0).T)
    L = float(d.sum())
    if L <= 0:
        return {"km": 0.0, "straight": 1.0, "reversal": 0.0}
    s = np.r_[0.0, np.cumsum(d)]
    at = lambda q: np.array([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])
    v1, v3 = at(L / 3) - p[0], p[-1] - at(2 * L / 3)
    n1, n3 = np.hypot(*v1), np.hypot(*v3)
    rev = float(np.degrees(np.arccos(np.clip(np.dot(v1, v3) / (n1 * n3), -1, 1)))) if n1 > 0 and n3 > 0 else 0.0
    return {"km": L / 1000.0, "straight": float(np.hypot(*(p[-1] - p[0])) / L), "reversal": rev}


def circles_back(m: dict) -> bool:
    return bool(m["km"] >= MIN_KM and (m["straight"] < STRAIGHT_MAX or m["reversal"] >= REVERSAL_MIN))


def simplify(p: np.ndarray, tol: float) -> np.ndarray:
    p = np.asarray(p, float)
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = p[j] - p[i]
        L = np.hypot(*d)
        q = p[i + 1:j] - p[i]
        dist = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 0 else np.hypot(q[:, 0], q[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return np.nonzero(keep)[0]


def tip_trim(pts, max_turn: float = TIP_TURN_MAX, tol: float = TIP_SIMPLIFY_M) -> tuple[int, int]:
    p = np.asarray(pts, float)
    n = len(p)
    if n < 3:
        return 0, n - 1
    v = simplify(p, tol)
    if len(v) < 3:
        return 0, n - 1
    seg = p[v[1:]] - p[v[:-1]]
    L = np.hypot(seg[:, 0], seg[:, 1])
    h = seg / np.maximum(L, 1e-9)[:, None]
    ang = np.arctan2(h[:, 1], h[:, 0])
    cos_max = np.cos(np.radians(max_turn))

    def body(w):
        c, s = (w * np.cos(2 * ang)).sum(), (w * np.sin(2 * ang)).sum()
        if np.hypot(c, s) < 1e-6 * max(w.sum(), 1e-9):
            t = h[int(np.argmax(w))]
        else:
            a = 0.5 * np.arctan2(s, c)
            t = np.array([np.cos(a), np.sin(a)])
        best = (0.0, 0, -1)
        for sgn in (1.0, -1.0):
            ok = np.nonzero((h @ (sgn * t)) >= cos_max)[0]
            if len(ok) and L[ok[0]:ok[-1] + 1].sum() > best[0]:
                best = (float(L[ok[0]:ok[-1] + 1].sum()), int(ok[0]), int(ok[-1]))
        return best

    _, k0, k1 = body(L)
    if k1 < 0:
        return 0, n - 1
    w = np.zeros_like(L)
    w[k0:k1 + 1] = L[k0:k1 + 1]
    _, k0b, k1b = body(w)
    if k1b >= 0:
        k0, k1 = k0b, k1b
    return int(v[k0]), int(v[k1 + 1])


def bends(pts, arm: float = BEND_ARM_M, min_arm: float = BEND_MIN_ARM_M, tol: float = TIP_SIMPLIFY_M) -> list[tuple[float, int]]:
    p = np.asarray(pts, float)
    if len(p) < 3:
        return []
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    L = float(s[-1])
    at = lambda q: np.array([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])
    out = []
    for k in simplify(p, tol)[1:-1]:
        a, b = s[k], L - s[k]
        if a < min_arm or b < min_arm:
            continue
        back, fwd = p[k] - at(s[k] - min(arm, a)), at(s[k] + min(arm, b)) - p[k]
        n1, n2 = np.hypot(*back), np.hypot(*fwd)
        if n1 > 0 and n2 > 0:
            out.append((float(np.degrees(np.arccos(np.clip(back @ fwd / (n1 * n2), -1, 1)))), int(k)))
    return out


def bend_trim(pts, max_bend: float = BEND_MAX, arm: float = BEND_ARM_M, min_arm: float = BEND_MIN_ARM_M, tol: float = TIP_SIMPLIFY_M) -> tuple[int, int]:
    p = np.asarray(pts, float)
    n = len(p)
    cuts = sorted(k for t, k in bends(p, arm, min_arm, tol) if t >= max_bend)
    if not cuts:
        return 0, n - 1
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    ends = [0] + cuts + [n - 1]
    j = int(np.argmax([s[b] - s[a] for a, b in zip(ends[:-1], ends[1:])]))
    return int(ends[j]), int(ends[j + 1])
