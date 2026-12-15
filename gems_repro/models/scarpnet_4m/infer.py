#!/usr/bin/env python3
"""Run the trained scarp model over the whole lidar-covered scored area and write one raster.

Output: uint8 GeoTIFF on the contest grid's origin at --out-res metres. 0 = no data or not run;
1..255 = scarp logit clipped to [-8, 8] (value = 1 + 254 x (logit + 8) / 16). Each output cell keeps
the largest logit of the model cells inside it, so thin lines survive the coarsening.

  python scripts/scarpnet/infer.py --model RUN/model.pt --labels data/scarpnet/labels --lidar data/lidar4m \
      --out RUN/scarp_logit_8m.tif [--out-res 8] [--base 32]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio.transform import from_origin
from rasterio.windows import Window

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geo import mosaic, tile_index  # noqa: E402
from model import UNet, terrain_channels  # noqa: E402

LOGIT_LO, LOGIT_HI = -8.0, 8.0


def encode(logit):
    v = 1 + 254 * (np.clip(logit, LOGIT_LO, LOGIT_HI) - LOGIT_LO) / (LOGIT_HI - LOGIT_LO)
    return np.where(np.isfinite(logit), np.round(v), 0).astype("uint8")


def decode(v):
    """uint8 raster values back to logits (NaN where 0)."""
    v = np.asarray(v, "float32")
    return np.where(v > 0, LOGIT_LO + (v - 1) * (LOGIT_HI - LOGIT_LO) / 254, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True, help="folder with labels.json (grid) and mask100.npz (scored, cov)")
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-res", type=float, default=8.0)
    ap.add_argument("--block", type=int, default=1792, help="block size in model pixels")
    ap.add_argument("--margin", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N blocks (smoke test)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    ck = torch.load(a.model, map_location=dev)
    res = float(ck["res"])
    model = UNet(ck["in_ch"], ck["cfg"]["base"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    f = int(round(a.out_res / res))
    assert f >= 1 and abs(f * res - a.out_res) < 1e-6, "out-res must be a whole multiple of the model resolution"
    assert a.block % (16 * f) == 0 and a.margin % 16 == 0

    grid = json.load(open(os.path.join(a.labels, "labels.json")))["meta"]["grid"]
    m100 = np.load(os.path.join(a.labels, "mask100.npz"))
    want = m100["scored"] & m100["cov"]
    gx0, gy0, cell = grid["x0"], grid["y0"], grid["px_m"]
    W = int(round(grid["cols"] * cell / a.out_res))
    H = int(round(grid["rows"] * cell / a.out_res))
    bo = a.block // f                       # block size in output pixels
    blocks = []
    for r0 in range(0, H, bo):
        for c0 in range(0, W, bo):
            ra, rb = int(r0 * a.out_res // cell), int(min(H, r0 + bo) * a.out_res // cell) + 1
            ca, cb = int(c0 * a.out_res // cell), int(min(W, c0 + bo) * a.out_res // cell) + 1
            if want[ra:rb, ca:cb].any():
                blocks.append((r0, c0))
    if a.limit:
        blocks = blocks[len(blocks) // 2: len(blocks) // 2 + a.limit]
    print(f"{len(blocks)} blocks of {a.block * res / 1000:.1f} km at {res} m; output {W} x {H} at {a.out_res} m; device {dev}", flush=True)

    idx = tile_index(a.lidar)
    n = a.block + 2 * a.margin

    def load(b):
        r0, c0 = b
        x0 = gx0 + c0 * a.out_res - a.margin * res
        y1 = gy0 - r0 * a.out_res + a.margin * res
        return b, mosaic(idx, x0, y1, res, n)

    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=grid["crs"], nodata=0,
                transform=from_origin(gx0, gy0, a.out_res, a.out_res), compress="deflate", tiled=True,
                blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0 = time.time()
    with rasterio.open(a.out, "w", **prof) as dst, ThreadPoolExecutor(a.workers) as ex, torch.no_grad():
        for j, (b, z) in enumerate(ex.map(load, blocks), 1):
            valid_np = np.isfinite(z)
            if valid_np.any():
                zt = torch.from_numpy(z).to(dev)[None, None]
                valid = torch.isfinite(zt)
                med = torch.nanmedian(zt).nan_to_num(0.0)
                zt = torch.where(valid, zt, med) - med
                with torch.autocast(dev.type, enabled=amp):
                    lg = model(terrain_channels(zt, valid, res)).float()
                lg = torch.where(valid, lg, torch.full_like(lg, -1e4))
                core = lg[:, :, a.margin:-a.margin, a.margin:-a.margin]
                if f > 1:
                    core = F.max_pool2d(core, f)
                out = core[0, 0].cpu().numpy()
                out[out < -1e3] = np.nan
                r0, c0 = b
                h, w = min(bo, H - r0), min(bo, W - c0)
                dst.write(encode(out[:h, :w]), 1, window=Window(c0, r0, w, h))
            if j % 25 == 0 or j == len(blocks):
                print(f"{j}/{len(blocks)} blocks, {time.time() - t0:.0f} s", flush=True)
    print("wrote", a.out, f"{os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
