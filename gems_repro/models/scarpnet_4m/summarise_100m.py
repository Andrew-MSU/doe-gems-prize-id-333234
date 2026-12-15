#!/usr/bin/env python3
"""Summarise the ScarpNet run01 8 m field on the 100 m contest grid: per cell, the strongest logit and
the mean logit. Read-only on Drive; writes two .npy files under ./data/work/."""
import sys
import time

import numpy as np
import rasterio
from rasterio.windows import Window

SRC = "./data/scarpnet/runs/run01/scarp_logit_8m_run01.tif"
H, W = 3730, 3292
STRIP = 250


def main():
    t0 = time.time()
    mx = np.zeros((H, W), np.uint8)
    sm = np.zeros((H, W), np.float32)
    ct = np.zeros((H, W), np.float32)
    with rasterio.open(SRC) as d:
        assert d.transform.a == 8.0 and d.transform.c == 243350.0 and d.transform.f == 4508550.0
        ce = np.round(np.arange(W + 1) * 12.5).astype(int)
        for r0 in range(0, H, STRIP):
            r1 = min(r0 + STRIP, H)
            re = np.round(np.arange(r0, r1 + 1) * 12.5).astype(int)
            a = d.read(1, window=Window(0, int(re[0]), d.width, int(re[-1] - re[0])))
            if a.shape[1] < ce[-1]:
                a = np.pad(a, ((0, 0), (0, ce[-1] - a.shape[1])))
            idx_r = (re[:-1] - re[0])
            m1 = np.maximum.reduceat(a, idx_r, axis=0)
            mx[r0:r1] = np.maximum.reduceat(m1, ce[:-1], axis=1)[:, :W]
            f = a.astype(np.float32)
            s1 = np.add.reduceat(f, idx_r, axis=0)
            sm[r0:r1] = np.add.reduceat(s1, ce[:-1], axis=1)[:, :W]
            c1 = np.add.reduceat((a > 0).astype(np.float32), idx_r, axis=0)
            ct[r0:r1] = np.add.reduceat(c1, ce[:-1], axis=1)[:, :W]
            print(f"rows {r0}-{r1}  {time.time() - t0:.0f} s", flush=True)
    logit = lambda v: np.where(v > 0, -8 + (v - 1) * 16 / 254, np.nan)
    np.save("./data/work/run01_100m_maxlogit.npy", logit(mx.astype(np.float32)).astype(np.float32))
    mean_v = np.where(ct > 0, sm / np.maximum(ct, 1), 0)      # mean of raster values over cells that have data (zeros add nothing to the sum)
    np.save("./data/work/run01_100m_meanlogit.npy", logit(mean_v).astype(np.float32))
    np.save("./data/work/run01_100m_coverage.npy", (ct / 156.25).astype(np.float32))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
