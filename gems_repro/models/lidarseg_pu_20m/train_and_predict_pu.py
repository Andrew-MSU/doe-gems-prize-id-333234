#!/usr/bin/env python3
"""Prepare 6-channel 100 m context (`ctx100`), train 16-channel `PU_Sharp` U-Nets (`seed0..2`), and run 8x TTA OOF inference."""
from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage as ndi

from gems_repro.config import DataPaths
from gems_repro.features.geomorphic_masks import compute_flat_and_interior_masks
from gems_repro.features.rasterize_vectors import rasterize_ds249_gpkg_100m, rasterize_vector_lines_100m
from gems_repro.models.lidarseg_pu_20m.common_pu import (
    BLOCK100,
    CELLS,
    IN_CH,
    NEG,
    PAD,
    POS,
    RES,
    DataPU,
    UNet,
    encode,
    fold_map100,
    terrain_and_ctx_channels,
)
from gems_repro.models.ridge_drawer import extract_model_lines


def build_ctx100(valid100: np.ndarray, flat100: np.ndarray, scarp1m_tif: Path, geodawn_tif: Path) -> np.ndarray:
    """Build the 6 rotation-invariant float16 100 m context channels (`d_flat`, `scarp1m` x3, `GeoDAWN` x2)."""
    d_flat = ndi.distance_transform_edt(~flat100).astype(np.float32)
    ch_dflat = np.tanh(d_flat / 25.0)

    with rasterio.open(scarp1m_tif) as s:
        desc = list(s.descriptions)
        scarp_h = s.read(desc.index("scarp_h_p99") + 1).astype(np.float32)
        brk_b8 = s.read(desc.index("brk_b8_p99") + 1).astype(np.float32)
        coh = s.read(desc.index("coherence") + 1).astype(np.float32)

    with rasterio.open(geodawn_tif) as g:
        gdesc = [d.split(" - ")[0].strip() if d else "" for d in g.descriptions]
        tmi_hg = g.read(gdesc.index("tmi_hg") + 1).astype(np.float32)
        grav_hg = g.read(gdesc.index("iso_grav_anom_hg") + 1).astype(np.float32)

    raw_list = [
        ("d_flat_tanh25", ch_dflat, False),
        ("scarp1m_h_p99", scarp_h, True),
        ("scarp1m_brk_b8_p99", brk_b8, True),
        ("scarp1m_coherence", coh, True),
        ("geodawn_tmi_hg", tmi_hg, True),
        ("geodawn_iso_grav_hg", grav_hg, True),
    ]
    out = np.zeros((len(raw_list), valid100.shape[0], valid100.shape[1]), dtype=np.float16)
    for i, (_nm, arr, log_norm) in enumerate(raw_list):
        fin = np.isfinite(arr) & valid100 & (np.abs(arr) < 1e20) & (arr > -900.0 if "scarp1m" in _nm else True)
        x = np.where(fin, arr, 0.0).astype(np.float32)
        if log_norm:
            vals = x[fin]
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 90) - np.percentile(vals, 10))
            x = np.arcsinh((x - med) / max(iqr, 1e-5))
            x = np.where(fin, np.clip(x / 3.0, -3.0, 3.0), 0.0)
        else:
            x = np.where(valid100, x, 0.0)
        out[i] = x.astype(np.float16)
    return out


def _rasterize_bridge_20m(bridge_zip: Path, shape20: tuple[int, int], tr100: Affine, crs) -> np.ndarray:
    tr20 = Affine(tr100.a / CELLS, tr100.b, tr100.c, tr100.d, tr100.e / CELLS, tr100.f)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(bridge_zip) as z_out:
            z_out.extract("BRIDGE_LiDARfaults.zip", tmp)
        shp_dir = os.path.join(tmp, "faults")
        with zipfile.ZipFile(os.path.join(tmp, "BRIDGE_LiDARfaults.zip")) as z_in:
            z_in.extractall(shp_dir)
        shps = glob.glob(os.path.join(shp_dir, "**", "*.shp"), recursive=True)
        gdf = gpd.read_file(shps[0])
        gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(crs)
        shapes = [(geom, 1) for geom in gdf.geometry]
        return features.rasterize(shapes, out_shape=shape20, transform=tr20, fill=0, all_touched=False, dtype="uint8") > 0


def _rasterize_young_faults_100m(young_zip: Path, known_tif: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(young_zip) as zf:
            zf.extractall(tmp)
        shps = glob.glob(os.path.join(tmp, "**", "*.shp"), recursive=True)
        return rasterize_vector_lines_100m(shps[0], known_tif)


def build_pu_labels20(paths: DataPaths, known100: np.ndarray, inside100: np.ndarray, flat100: np.ndarray, tr100: Affine, crs) -> np.ndarray:
    """Build 20 m scarp-snapped positive + PU-decontaminated negative label array."""
    H100, W100 = known100.shape
    H20, W20 = H100 * CELLS, W100 * CELLS
    dk100 = ndi.distance_transform_edt(~known100)

    pc27, _ = extract_model_lines(np.load(paths.oof_pc27_npy), known100, inside100, target_px=12100, dk=dk100)
    nbmg = rasterize_vector_lines_100m(paths.nbmg_quaternary_geojson, paths.existing_faults_tif)
    dohr = _rasterize_young_faults_100m(paths.nbmg_young_faults_zip, paths.existing_faults_tif)
    ds249 = rasterize_ds249_gpkg_100m(paths.ds249_older_gpkg, paths.existing_faults_tif)
    pool_m = np.zeros((H100, W100), dtype=bool)
    for s in json.loads(paths.pool_strands_json.read_text(encoding="utf-8"))["strands"]:
        pool_m[s["rows"], s["cols"]] = True

    cand_union100 = (pc27 | nbmg | dohr | ds249 | pool_m) & inside100
    pu_ignore100 = (ndi.distance_transform_edt(~cand_union100) <= 3.0) | (dk100 <= 3.0)
    snap_targets100 = ((known100 & ~flat100) | (nbmg & ~flat100 & (dk100 > 10.0))) & inside100
    bridge20 = _rasterize_bridge_20m(paths.bridge_gis_zip, (H20, W20), tr100, crs)

    elev20 = np.load(paths.elev20_dm_npy, mmap_mode="r")
    fm100 = fold_map100((H100, W100), 4)
    code20 = np.zeros((H20, W20), dtype=np.uint8)
    strip_h100 = 300
    pad20 = 16

    for r100_0 in range(0, H100, strip_h100):
        r100_1 = min(r100_0 + strip_h100, H100)
        r20_0, r20_1 = r100_0 * CELLS, r100_1 * CELLS
        ra, rb = max(r20_0 - pad20, 0), min(r20_1 + pad20, H20)
        e_raw = np.asarray(elev20[ra:rb])
        val = e_raw > 0
        z = np.where(val, e_raw.astype(np.float32) * 0.1, np.nan)
        med = float(np.nanmedian(z)) if val.any() else 0.0
        zf = np.where(val, z, med)
        s = ndi.gaussian_filter(zf, 2.0)
        gy, gx = np.gradient(s, RES)
        gyy, gyx = np.gradient(gy, RES)
        gxy, gxx = np.gradient(gx, RES)
        gn2 = gx * gx + gy * gy + 1e-6
        dnn = (gx * gx * gxx + 2.0 * gx * gy * 0.5 * (gxy + gyx) + gy * gy * gyy) / gn2
        toe_score = np.where(val, np.maximum(dnn, 0.0) + 0.15 * np.sqrt(gn2), -1.0)
        sl_core = slice(r20_0 - ra, r20_1 - ra)
        toe_core = toe_score[sl_core]
        val_core = val[sl_core]

        h_blk = r100_1 - r100_0
        t5 = toe_core.reshape(h_blk, CELLS, W100, CELLS)
        flat_idx = t5.transpose(0, 2, 1, 3).reshape(h_blk, W100, CELLS * CELLS)
        top2 = np.argpartition(flat_idx, -2, axis=-1)[..., -2:]
        pos_snap = np.zeros((h_blk, W100, CELLS * CELLS), dtype=bool)
        rr_i, cc_i = np.ogrid[:h_blk, :W100]
        pos_snap[rr_i[..., None], cc_i[..., None], top2] = True
        pos_snap &= snap_targets100[r100_0:r100_1, :, None]
        pos20 = pos_snap.reshape(h_blk, W100, CELLS, CELLS).transpose(0, 2, 1, 3).reshape(h_blk * CELLS, W20)
        pos20 |= bridge20[r20_0:r20_1]
        pos20 &= val_core

        d_pos20 = ndi.distance_transform_edt(~pos20)
        pu_ig20 = np.repeat(np.repeat(pu_ignore100[r100_0:r100_1], CELLS, axis=0), CELLS, axis=1)
        ins20 = np.repeat(np.repeat(inside100[r100_0:r100_1], CELLS, axis=0), CELLS, axis=1)
        fm20 = np.repeat(np.repeat(fm100[r100_0:r100_1], CELLS, axis=0), CELLS, axis=1)
        neg20 = ins20 & val_core & ~pos20 & (d_pos20 > 5.0) & ~pu_ig20
        code20[r20_0:r20_1] = (pos20.astype(np.uint8) * POS) | (neg20.astype(np.uint8) * NEG) | (fm20 << 2)

    return code20


def pu_sharp_loss(lg: torch.Tensor, c: torch.Tensor, vin: torch.Tensor, fold: int, pos_weight: float = 6.0) -> torch.Tensor:
    lg = lg[:, 0].float()
    in_fold = vin & ((c >> 2) != fold)
    pos_m = in_fold & ((c & POS) > 0)
    neg_m = in_fold & ((c & NEG) > 0)
    y = pos_m.float()
    w = y * pos_weight + neg_m.float()
    bce = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    if neg_m.any():
        neg_vals = F.softplus(lg[neg_m])
        bg_hard = neg_vals.topk(max(1, int(0.02 * neg_vals.numel()))).values.mean()
    else:
        bg_hard = lg.new_zeros(())
    labeled = pos_m | neg_m
    if pos_m.any() and labeled.any():
        p = torch.sigmoid(lg[labeled])
        yt = y[labeled]
        tp = (p * yt).sum()
        fp = (p * (1.0 - yt)).sum()
        fn = ((1.0 - p) * yt).sum()
        soft_dti = 1.0 - (tp + 1.0) / (tp + 0.2 * fp + 0.8 * fn + 1.0)
    else:
        soft_dti = lg.new_zeros(())
    return bce + 0.35 * bg_hard + 0.35 * soft_dti


@torch.no_grad()
def predict_tile_tta(model: UNet, x: torch.Tensor, n_tta: int, amp: bool) -> torch.Tensor:
    h, w = x.shape[-2:]
    acc = torch.zeros((h, w), device=x.device)
    for t in range(n_tta):
        k, flip = t % 4, t >= 4
        y = torch.rot90(x, k, (-2, -1))
        if flip:
            y = y.flip(-1)
        ph, pw = (-y.shape[2]) % 16, (-y.shape[3]) % 16
        if ph or pw:
            y = F.pad(y, (0, pw, 0, ph), mode="replicate")
        with torch.autocast(x.device.type, enabled=amp):
            lg = model(y.contiguous()).float()[0, 0]
        lg = lg[:lg.shape[0] - ph if ph else None, :lg.shape[1] - pw if pw else None]
        if flip:
            lg = lg.flip(-1)
        acc += torch.rot90(lg, -k, (-2, -1))
    return acc / n_tta


def train_and_predict_pu_seed(
    data: DataPU,
    run_dir: Path,
    *,
    seed: int = 0,
    steps: int = 3500,
    base: int = 32,
    crop: int = 512,
    batch: int = 8,
    lr: float = 2e-3,
    tta: int = 8,
    tile: int = 640,
    margin: int = 128,
) -> tuple[Path, Path]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    run_dir.mkdir(parents=True, exist_ok=True)
    mx = np.full((data.H100, data.W100), np.nan, "float32")
    mn = np.full((data.H100, data.W100), np.nan, "float32")
    t0 = time.time()

    for f in range(data.folds):
        ckpt_p = run_dir / f"model_fold{f}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model = UNet(ck["in_ch"], ck["base"]).to(dev)
            model.load_state_dict(ck["state"])
        else:
            assert data.code20 is not None, "Training requires `code20` labels"
            rng = np.random.default_rng([seed, f])
            torch.manual_seed(seed * 10 + f)
            v = data.cov >= 0.5
            pr, pc = np.nonzero(data.pos100_any & v & (data.fm != f))
            gr, gc = np.nonzero(data.inside & ~data.flat100 & v & (data.fm != f))
            model = UNet(IN_CH, base).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.08)
            scaler = torch.amp.GradScaler(enabled=amp)
            model.train()
            for _step in range(1, steps + 1):
                zb, vb, ctxb, cb = [], [], [], []
                for _ in range(batch):
                    if len(pr) and rng.random() < 0.60:
                        j = rng.integers(len(pr))
                        r0 = pr[j] * CELLS + 2 - rng.integers(crop // 4, 3 * crop // 4)
                        c0 = pc[j] * CELLS + 2 - rng.integers(crop // 4, 3 * crop // 4)
                    else:
                        j = rng.integers(len(gr))
                        r0 = gr[j] * CELLS + 2 - crop // 2
                        c0 = gc[j] * CELLS + 2 - crop // 2
                    r0, c0 = int(np.clip(r0, 0, data.H - crop)), int(np.clip(c0, 0, data.W - crop))
                    z, val, ctx = data.window(r0, c0, crop, crop)
                    code = data.labels(r0, c0, crop, crop)
                    rot = int(rng.integers(4))
                    if rng.random() < 0.5:
                        z, val, ctx, code = z[:, ::-1], val[:, ::-1], ctx[:, :, ::-1], code[:, ::-1]
                    if rot:
                        z, val, code = np.rot90(z, rot), np.rot90(val, rot), np.rot90(code, rot)
                        ctx = np.rot90(ctx, rot, axes=(1, 2))
                    zb.append(np.ascontiguousarray(z))
                    vb.append(np.ascontiguousarray(val))
                    ctxb.append(np.ascontiguousarray(ctx))
                    cb.append(np.ascontiguousarray(code))
                zt = torch.from_numpy(np.stack(zb)).to(dev)[:, None]
                vt = torch.from_numpy(np.stack(vb)).to(dev)[:, None]
                ctxt = torch.from_numpy(np.stack(ctxb)).to(dev)
                x = terrain_and_ctx_channels(zt, vt, ctxt, RES)
                c_t = torch.from_numpy(np.stack(cb)).to(dev).long()
                vin = vt[:, 0, PAD:-PAD, PAD:-PAD]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=amp):
                    lg = model(x)
                    loss = pu_sharp_loss(lg, c_t, vin, f)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            torch.save({"in_ch": IN_CH, "base": base, "state": model.cpu().state_dict()}, ckpt_p)
            model.to(dev)

        model.eval()
        for br in range(0, data.H100, BLOCK100):
            for bc in range(0, data.W100, BLOCK100):
                if data.fm[br, bc] != f or not (data.cov[br:br + BLOCK100, bc:bc + BLOCK100] > 0).any():
                    continue
                r_end, c_end = min((br + BLOCK100) * CELLS, data.H), min((bc + BLOCK100) * CELLS, data.W)
                for r0 in range(br * CELLS, r_end, tile):
                    for c0 in range(bc * CELLS, c_end, tile):
                        h, w = min(tile, r_end - r0), min(tile, c_end - c0)
                        if not (data.cov[r0 // CELLS:(r0 + h) // CELLS, c0 // CELLS:(c0 + w) // CELLS] > 0).any():
                            continue
                        z, val, ctx = data.window(r0 - margin, c0 - margin, h + 2 * margin, w + 2 * margin)
                        zt = torch.from_numpy(z).to(dev)[None, None]
                        vt = torch.from_numpy(val).to(dev)[None, None]
                        ctxt = torch.from_numpy(ctx).to(dev)[None]
                        x = terrain_and_ctx_channels(zt, vt, ctxt, RES)
                        lg = predict_tile_tta(model, x, tta, amp)[margin:margin + h, margin:margin + w]
                        ok = vt[0, 0, PAD + margin:PAD + margin + h, PAD + margin:PAD + margin + w]
                        lg_np = torch.where(ok, lg, torch.full_like(lg, float("nan"))).cpu().numpy()
                        g = lg_np.reshape(h // CELLS, CELLS, w // CELLS, CELLS)
                        fin = np.isfinite(g)
                        cnt = fin.sum(axis=(1, 3))
                        enough = cnt >= 13
                        top = np.where(fin, g, -np.inf).max(axis=(1, 3))
                        avg = np.where(fin, g, 0.0).sum(axis=(1, 3)) / np.maximum(cnt, 1)
                        R, C = slice(r0 // CELLS, (r0 + h) // CELLS), slice(c0 // CELLS, (c0 + w) // CELLS)
                        mx[R, C] = np.where(enough, top, np.nan)
                        mn[R, C] = np.where(enough, avg, np.nan)
        print(f"  PU_Sharp seed {seed} fold {f} complete ({time.time() - t0:.0f}s)", flush=True)

    p_max = run_dir / "oof_logit_100m_max.npy"
    p_mean = run_dir / "oof_logit_100m_mean.npy"
    np.save(p_max, mx)
    np.save(p_mean, mn)
    return p_max, p_mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--predict-only", action="store_true", help="Run OOF inference from existing model_fold0..3.pt checkpoints")
    args = ap.parse_args()

    paths = DataPaths.from_root(args.data_dir)
    with rasterio.open(paths.existing_faults_tif) as s:
        ef, tr, crs = s.read(1), s.transform, s.crs
    known100, inside100 = ef == 1, ef >= 0
    _, _, flat_cls = compute_flat_and_interior_masks(paths.existing_faults_tif, paths.geodawn_features_tif)
    ctx100 = build_ctx100(inside100, flat_cls, paths.scarp1m_tif, paths.geodawn_features_tif)
    code20 = None if args.predict_only else build_pu_labels20(paths, known100, inside100, flat_cls, tr, crs)
    data = DataPU(paths.elev20_dm_npy, ef, ctx100, flat100=flat_cls, code20=code20)

    for seed, sdir in enumerate(paths.pu_seed_dirs()):
        train_and_predict_pu_seed(data, sdir, seed=seed)


if __name__ == "__main__":
    main()
