"""Topologically safe removal of short (<=4 px), high-angle (>=35 deg) T-junction drainage/canyon spurs."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def prune_perp_spurs(
    mask: np.ndarray,
    protected: np.ndarray,
    max_spur_len: int = 4,
    min_angle_deg: float = 35.0,
    passes: int = 2,
) -> tuple[np.ndarray, dict]:
    """Prune short perpendicular canyon/wash spurs while guaranteeing zero severed trunks and preserving all dashes."""
    cur = mask.copy()
    H, W = cur.shape
    total_spurs, total_px = 0, 0
    st3 = np.ones((3, 3), dtype=bool)
    nb_k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

    for _ in range(passes):
        lab, _ = ndi.label(cur, st3)
        csz = np.bincount(lab.ravel())
        solid = cur & (csz[lab] >= 8)
        nb = ndi.convolve(solid.astype(np.uint8), nb_k, mode="constant")
        tips = np.argwhere(solid & (nb == 1))

        to_drop = np.zeros_like(cur)
        pass_spurs = 0
        for r0, c0 in tips:
            if protected[r0, c0]:
                continue
            path_rc = [(int(r0), int(c0))]
            r, c = int(r0), int(c0)
            prev = (-1, -1)
            junc = None
            for _step in range(max_spur_len):
                nbrs = [
                    (r + dr, c + dc)
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc) and 0 <= r + dr < H and 0 <= c + dc < W and solid[r + dr, c + dc] and (r + dr, c + dc) != prev
                ]
                if not nbrs:
                    break
                if len(nbrs) >= 2:
                    junc = (r, c)
                    path_rc.pop()
                    break
                prev = (r, c)
                r, c = nbrs[0]
                if nb[r, c] >= 3:
                    junc = (r, c)
                    break
                if protected[r, c]:
                    path_rc = []
                    break
                path_rc.append((r, c))

            if not junc or not path_rc:
                continue

            jr, jc = junc
            ra, rb = max(jr - 5, 0), min(jr + 6, H)
            ca, cb = max(jc - 5, 0), min(jc + 6, W)
            loc_after = solid[ra:rb, ca:cb].copy()
            for sr, sc in path_rc:
                if ra <= sr < rb and ca <= sc < cb:
                    loc_after[sr - ra, sc - ca] = False

            j_lr, j_lc = jr - ra, jc - ca
            j_nb = int(loc_after[max(j_lr - 1, 0):j_lr + 2, max(j_lc - 1, 0):j_lc + 2].sum()) - int(loc_after[j_lr, j_lc])
            if not loc_after[j_lr, j_lc] or j_nb < 2:
                continue

            loc_lab, _ = ndi.label(loc_after, st3)
            trunk_id = loc_lab[j_lr, j_lc]
            trunk_pts = np.argwhere(loc_lab == trunk_id)
            if len(trunk_pts) < 7:
                continue

            arr = trunk_pts.astype(np.float64)
            arr -= arr.mean(axis=0)
            _, vecs = np.linalg.eigh(arr.T @ arr)
            t_vec = vecs[:, 1]
            s_vec = np.array([r0 - jr, c0 - jc], dtype=np.float64)
            s_norm = float(np.linalg.norm(s_vec))
            if s_norm < 1e-6:
                continue
            cos_a = min(1.0, abs(float(np.dot(t_vec, s_vec / s_norm))))
            ang = float(np.degrees(np.arccos(cos_a)))
            if ang >= min_angle_deg:
                for sr, sc in path_rc:
                    to_drop[sr, sc] = True
                pass_spurs += 1

        dropped_now = int(to_drop.sum())
        if dropped_now == 0:
            break
        cur &= ~to_drop
        total_spurs += pass_spurs
        total_px += dropped_now

    return cur, {"spurs_removed": total_spurs, "spur_px_removed": total_px}
