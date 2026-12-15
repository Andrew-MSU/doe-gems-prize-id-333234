"""Candidate strand centerline ordering, dashing operators, and across-strike shift/side-centre-side rendering."""
from __future__ import annotations

import hashlib
from collections import deque

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import line as draw_line
from skimage.morphology import skeletonize

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def strand_id(rows, cols) -> str:
    order = np.lexsort((cols, rows))
    buf = np.column_stack([np.asarray(rows)[order], np.asarray(cols)[order]]).astype("<i4").tobytes()
    return hashlib.sha1(buf).hexdigest()[:10]


def centre_line(rows, cols) -> np.ndarray:
    """Longest shortest path through an 8-connected pixel group via two-pass BFS, as float `(N, 2)` `(row, col)`."""
    pts = list(zip(rows, cols))
    index = {p: i for i, p in enumerate(pts)}
    nbrs = [[] for _ in pts]
    for i, (r, c) in enumerate(pts):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                j = index.get((r + dr, c + dc))
                if j is not None and j != i:
                    nbrs[i].append(j)

    def bfs(start: int):
        prev = {start: -1}
        q = deque([start])
        last = start
        while q:
            u = q.popleft()
            last = u
            for v in nbrs[u]:
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        return last, prev

    a, _ = bfs(0)
    b, prev = bfs(a)
    path = []
    while b != -1:
        path.append(pts[b])
        b = prev[b]
    return np.asarray(path, dtype=float)


def dash_tier_map(mask: np.ndarray, every: int) -> np.ndarray:
    """1-in-`every` dashing along 8-connected pieces of `>= 3` pixels (`build_tier_map.dash`)."""
    out = np.zeros_like(mask, dtype=bool)
    lab, _ = ndi.label(mask, np.ones((3, 3), dtype=bool))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        rr, cc = np.nonzero(lab[sl] == i)
        if rr.size < 3:
            continue
        path = centre_line(rr + sl[0].start, cc + sl[1].start).astype(int)
        keep = path[every // 2::every]
        out[keep[:, 0], keep[:, 1]] = True
    return out


def dash_every(mask: np.ndarray, every: int) -> np.ndarray:
    """1-in-`every` dashing along 8-connected pieces of any length (`place_strands_on_model_line.dash`)."""
    out = np.zeros_like(mask, dtype=bool)
    lab, n = ndi.label(mask, np.ones((3, 3), dtype=bool))
    for sl, k in zip(ndi.find_objects(lab), range(1, n + 1)):
        rr, cc = np.nonzero(lab[sl] == k)
        path = centre_line(rr.tolist(), cc.tolist()).astype(int)
        keep = path[every // 2::every]
        out[sl][keep[:, 0], keep[:, 1]] = True
    return out


def _neighbour_pairs(rr: np.ndarray, cc: np.ndarray) -> list[tuple[int, int]]:
    idx = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rr, cc))}
    return [(i, idx[(r + dr, c + dc)]) for (r, c), i in idx.items() for dr, dc in NB8[4:] if (r + dr, c + dc) in idx]


def render_shifted_strands(
    strands: list[dict],
    elev_mean_100m: np.ndarray,
    valid: np.ndarray,
    known: np.ndarray,
    *,
    side: str,
    pattern_str: str = "1,-1",
    select_ids: set[str] | None = None,
    window: float = 6.0,
    sigma: float = 2.0,
    thin: bool = False,
) -> np.ndarray:
    """Render `v9.7a` strands shifted uphill/downhill/as-is or side-centre-side (`pattern_str='1,0,-1'`).

    Reproduces `build_shift_probes.py` pixel-for-pixel directly from `elev_mean_100m`.
    """
    z = elev_mean_100m.astype(np.float64).copy()
    bad = ~np.isfinite(z)
    if bad.any():
        z = z[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))]
    zs = ndi.gaussian_filter(z, sigma)
    gr, gc = np.gradient(zs)

    active = [s for s in strands if select_ids is None or s["id"] in select_ids]
    zigzag = side == "zigzag"
    pattern = [None if x.strip() == "x" else int(x) for x in pattern_str.split(",")] if zigzag else None
    sign = {"down": 1.0, "up": -1.0, "none": 0.0, "zigzag": 1.0}[side]

    H, W = valid.shape
    out = np.zeros((H, W), dtype=bool)
    for s in active:
        rr, cc = np.asarray(s["rows"]), np.asarray(s["cols"])
        if rr.size < 3:
            out[rr, cc] = True
            continue
        tgt = np.empty((rr.size, 2), dtype=int)
        keep = np.ones(rr.size, dtype=bool)
        for i in range(rr.size):
            near = (rr - rr[i]) ** 2 + (cc - cc[i]) ** 2 <= window ** 2
            if near.sum() < 3:
                near = np.ones(rr.size, dtype=bool)
            pr, pc = rr[near] - rr[near].mean(), cc[near] - cc[near].mean()
            _, v = np.linalg.eigh(np.array([[np.mean(pr * pr), np.mean(pr * pc)], [np.mean(pr * pc), np.mean(pc * pc)]]))
            t = v[:, 1]
            n = np.array([-t[1], t[0]])
            g = np.array([gr[rr[near], cc[near]].mean(), gc[rr[near], cc[near]].mean()])
            fall = -float(g @ n)
            if fall < 0:
                n = -n
            n = n * sign
            k = int(np.round(np.arctan2(n[0], n[1]) / (np.pi / 4)))
            step = np.array([int(np.round(np.sin(k * np.pi / 4))), int(np.round(np.cos(k * np.pi / 4)))]) * (sign != 0)
            if zigzag:
                along = cc[i] if abs(t[1]) >= abs(t[0]) else rr[i]
                mv = pattern[int(along) % len(pattern)]
                keep[i] = mv is not None
                step = step * (mv or 0)
            tgt[i] = rr[i] + step[0], cc[i] + step[1]
        tgt[:, 0] = np.clip(tgt[:, 0], 0, H - 1)
        tgt[:, 1] = np.clip(tgt[:, 1], 0, W - 1)
        r0, c0 = tgt[:, 0].min() - 1, tgt[:, 1].min() - 1
        loc = np.zeros((tgt[:, 0].max() - r0 + 2, tgt[:, 1].max() - c0 + 2), dtype=bool)
        loc[tgt[keep, 0] - r0, tgt[keep, 1] - c0] = True
        if not zigzag:
            for i, j in _neighbour_pairs(rr, cc):
                if max(abs(tgt[i, 0] - tgt[j, 0]), abs(tgt[i, 1] - tgt[j, 1])) > 1:
                    lr, lc = draw_line(tgt[i, 0] - r0, tgt[i, 1] - c0, tgt[j, 0] - r0, tgt[j, 1] - c0)
                    loc[lr, lc] = True
        if thin:
            loc = skeletonize(loc)
        lr, lc = np.nonzero(loc)
        out[lr + r0, lc + c0] = True

    return out & valid & ~known
