"""Humanstyle generator: pure code from data layers (q favorability, P5 evidence E = LLR_q+ctx+DEM, ridge coherence,
3DEP slope-break rank, DS-249 class lines). Hand traces are never read here. Params:
 seed, cont  : hysteresis on E' = E + w_dem*(sb_rank-0.5) + ds bonuses, restricted to crest lines (P5 crest or oriented crest)
 coh         : min ridge coherence; qmin: min q on line px
 excl        : min px from known faults; min_px: min component length (skeleton px); mean_q: min mean q per component
 w_ds        : dict class->nats bonus for px within 1 px of DS-249 lines of that class (thrust never gets a bonus)
 dsadd       : DS-249 classes traced directly where q >= qds (code-drawn from the map layer, not hand)
"""
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.filters import apply_hysteresis_threshold
S8 = np.ones((3, 3), bool)

class Fields:
    def __init__(self, C, win=None):
        sl = win or (slice(None), slice(None)); self.sl = sl
        g = lambda k: C[k][sl]
        self.valid, self.F, self.reno, self.q, self.E = g("valid"), g("F"), g("reno"), np.nan_to_num(g("q")), np.nan_to_num(g("E"), nan=-9)
        self.crest, self.ocrest, self.coh, self.ocoh, self.sb = g("crest"), g("ocrest"), g("coh"), g("ocoh"), np.nan_to_num(g("sb_rank"), nan=.5)
        self.dk = ndimage.distance_transform_edt(~self.F)
        self.ds = {k: ndimage.distance_transform_edt(~g("ds_" + k)) <= 1 for k in ("scarp", "concealed", "inferred", "known", "thrust")}
        self.inner = ndimage.distance_transform_edt(np.pad(self.valid, 1))[1:-1, 1:-1] > 5
        self.ok = self.valid & self.inner & ~self.reno

def generate(f, p):
    E = f.E + p.get("w_dem", 0.0) * (f.sb - 0.5)
    for k, w in p.get("w_ds", {}).items(): E = E + w * f.ds[k]
    crest = f.crest if p.get("crest", "p5") == "p5" else (f.ocrest if p["crest"] == "o" else (f.crest | f.ocrest))
    coh = f.coh if p.get("crest", "p5") == "p5" else np.maximum(f.coh, f.ocoh)
    far = f.ok & (f.dk > p["excl"])
    low = crest & far & (coh >= p["coh"]) & (f.q >= p.get("qmin", 0))
    for k in p.get("dsadd", []): low |= f.ds[k] & far & (f.q >= p.get("qds", .2))
    m = apply_hysteresis_threshold(np.where(low, E, -99), p["cont"], p["seed"])
    if p.get("gap", 0): m = ndimage.binary_closing(m, S8, iterations=p["gap"]) | m; m &= far
    sk = np.asarray(skeletonize(m), bool) & far
    lab, n = ndimage.label(sk, S8)
    if n:
        idx = np.arange(1, n + 1); size = ndimage.sum(sk, lab, idx); mq = ndimage.mean(f.q, lab, idx)
        keep = np.r_[False, (size >= p["min_px"]) & (mq >= p.get("mean_q", 0))]; sk &= keep[lab]
    if p.get("drop_thrust", True):  # Andrew rule: drop DS-249 thrust matches (component majority on thrust lines)
        lab, n = ndimage.label(sk, S8)
        if n:
            fr = ndimage.mean(f.ds["thrust"], lab, np.arange(1, n + 1)); sk &= ~np.r_[False, fr >= .5][lab]
    return sk
