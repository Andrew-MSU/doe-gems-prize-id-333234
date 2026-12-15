#!/usr/bin/env python3
"""Generate fault predictions on new GeoDAWN-format data samples using trained PyTorch fold weights.

Per Official Rules §3.2 / §3.5 ("sufficiently reproduce the winning results and generate predictions
on new data samples"), this entrypoint runs the saved multi-fold 20 m Lidar (`L4`, `Loff4`, and
optional 16-ch `PU_Sharp`) and/or 100 m GeoDAWN+DEM (`FaultSeg`) `.pt` checkpoints with 8-way dihedral
test-time augmentation on any new region matching the competition raster schema, applies the flat-ground,
incised-trench, and topological/terrain filters, and writes a DrivenData-compliant binary GeoTIFF.

Usage:
  python predict_new_region.py \
      --models-dir ./data/models \
      --known /path/to/new_existing_faults.tif \
      --geodawn /path/to/new_geodawn_features.tif \
      --elev20 /path/to/new_elev20_dm.npy \
      --scarp1m /path/to/new_scarp1m_3bands_100m.tif \
      --out ./outputs/new_region_predictions_newonly.tif
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from gems_repro.assembly.despur import prune_perp_spurs
from gems_repro.features.geomorphic_masks import compute_flat_and_interior_masks, compute_incised_trench_mask
from gems_repro.io_utils import read_known, write_newonly
from gems_repro.models.faultseg_100m.unet import UNet as UNetBase
from gems_repro.models.lidarseg_20m.train_and_predict import (
    CELLS,
    PAD,
    RES,
    LidarData20m,
    predict_tile_tta,
    terrain_channels,
)
from gems_repro.models.lidarseg_pu_20m.common_pu import DataPU, terrain_and_ctx_channels
from gems_repro.models.lidarseg_pu_20m.train_and_predict_pu import build_ctx100
from gems_repro.models.ridge_drawer import draw_ridges
from gems_repro.proposals.strand_pool import dash_tier_map


@torch.no_grad()
def predict_20m_ensemble_new_region(
    ckpt_paths: list[Path],
    elev20_path: Path,
    ef100: np.ndarray,
    *,
    ctx100: np.ndarray | None = None,
    tta: int = 8,
    tile: int = 640,
    margin: int = 128,
) -> np.ndarray:
    """Average logits across all fold & seed `.pt` checkpoints on a new study region."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    is_pu = ctx100 is not None
    data = DataPU(elev20_path, ef100, ctx100) if is_pu else LidarData20m(elev20_path, ef100)

    models = []
    for cp in ckpt_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m = UNetBase(ck["in_ch"], ck["base"]).to(dev)
        m.load_state_dict(ck["state"])
        m.eval()
        models.append(m)

    mx = np.full((data.H100, data.W100), np.nan, "float32")
    for r0 in range(0, data.H, tile):
        for c0 in range(0, data.W, tile):
            h, w = min(tile, data.H - r0), min(tile, data.W - c0)
            if not (data.cov[r0 // CELLS:(r0 + h) // CELLS, c0 // CELLS:(c0 + w) // CELLS] > 0).any():
                continue
            if is_pu:
                z, val, ctx = data.window(r0 - margin, c0 - margin, h + 2 * margin, w + 2 * margin)
                zt = torch.from_numpy(z).to(dev)[None, None]
                vt = torch.from_numpy(val).to(dev)[None, None]
                ctxt = torch.from_numpy(ctx).to(dev)[None]
                x = terrain_and_ctx_channels(zt, vt, ctxt, RES)
            else:
                z, val = data.window(r0 - margin, c0 - margin, h + 2 * margin, w + 2 * margin)
                zt = torch.from_numpy(z).to(dev)[None, None]
                vt = torch.from_numpy(val).to(dev)[None, None]
                x = terrain_channels(zt, vt, RES)[:, :, PAD:-PAD, PAD:-PAD]

            lg_sum = sum(predict_tile_tta(m, x, tta, amp)[margin:margin + h, margin:margin + w] for m in models)
            lg = lg_sum / len(models)
            ok = vt[0, 0, PAD + margin:PAD + margin + h, PAD + margin:PAD + margin + w]
            lg_np = torch.where(ok, lg, torch.full_like(lg, float("nan"))).cpu().numpy()
            g = lg_np.reshape(h // CELLS, CELLS, w // CELLS, CELLS)
            fin = np.isfinite(g)
            cnt = fin.sum(axis=(1, 3))
            top = np.where(fin, g, -np.inf).max(axis=(1, 3))
            R, C = slice(r0 // CELLS, (r0 + h) // CELLS), slice(c0 // CELLS, (c0 + w) // CELLS)
            mx[R, C] = np.where(cnt >= 13, top, np.nan)
    return mx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True, help="Directory containing trained model_fold*.pt checkpoints")
    ap.add_argument("--known", required=True, help="New region existing_faults.tif (-1 outside, 0 valid, 1 known fault)")
    ap.add_argument("--geodawn", required=True, help="New region 19-band gems-geodawn-numerical-features.tif")
    ap.add_argument("--elev20", required=True, help="New region 20 m lidar elevation elev20_dm.npy")
    ap.add_argument("--scarp1m", default="", help="Optional new region 1 m scarp features GeoTIFF (enables 16-ch PU_Sharp)")
    ap.add_argument("--out", required=True, help="Output prediction GeoTIFF path")
    ap.add_argument("--tta", type=int, default=8)
    args = ap.parse_args()

    mdir = Path(args.models_dir)
    known, valid, prof, _ = read_known(args.known)
    import rasterio
    with rasterio.open(args.known) as s:
        ef = s.read(1)
    scored = valid & ~known
    dk = ndi.distance_transform_edt(~known)
    flat_mask, _, flat_cls = compute_flat_and_interior_masks(args.known, args.geodawn)
    trench_mask = compute_incised_trench_mask(args.known, flat_mask, args.elev20)
    allowed = scored & ~flat_mask & ~trench_mask & (dk > 10.0)

    off_ckpts = sorted(Path(p) for p in glob.glob(str(mdir / "lidarseg_offflat" / "*" / "model_fold*.pt")))
    l4_ckpts = sorted(Path(p) for p in glob.glob(str(mdir / "lidarseg_l4" / "*" / "model_fold*.pt")))
    assert off_ckpts or l4_ckpts, f"No LidarSeg .pt checkpoints found under {mdir}"

    lg_20m = predict_20m_ensemble_new_region(off_ckpts + l4_ckpts, Path(args.elev20), ef, tta=args.tta)
    p_ens = np.where(np.isfinite(lg_20m) & valid, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(lg_20m), -20, 20))), 0.0).astype("float32")

    if args.scarp1m and Path(args.scarp1m).exists():
        pu_ckpts = sorted(Path(p) for p in glob.glob(str(mdir / "lidarseg_pu_sharp" / "pu_sharp_seed*" / "model_fold*.pt")))
        if pu_ckpts:
            ctx100 = build_ctx100(valid, flat_cls, Path(args.scarp1m), Path(args.geodawn))
            lg_pu = predict_20m_ensemble_new_region(pu_ckpts, Path(args.elev20), ef, ctx100=ctx100, tta=args.tta)
            p_pu = np.where(np.isfinite(lg_pu) & valid, 1.0 / (1.0 + np.exp(-np.clip(np.nan_to_num(lg_pu), -20, 20))), 0.0).astype("float32")
            p_ens = (0.55 * p_pu + 0.45 * p_ens).astype("float32")

    # Render DTI-optimal tiered ridges (high-confidence solid + mid-confidence 1-in-3 dashes, despurred)
    solid = draw_ridges(p_ens, 0.60 * 0.62, 0.62, allowed, min_px=6)
    mid = draw_ridges(p_ens, 0.62 * 0.44, 0.44, allowed, min_px=7) & (ndi.distance_transform_edt(~solid) > 3.0)
    pred = (solid | dash_tier_map(mid, 3)) & allowed
    pred, _ = prune_perp_spurs(pred, np.zeros_like(pred))
    sha = write_newonly(args.out, pred & scored, prof)
    print(f"Wrote new-region prediction: {args.out} ({int(pred.sum()):,} px, sha256={sha})")


if __name__ == "__main__":
    main()
