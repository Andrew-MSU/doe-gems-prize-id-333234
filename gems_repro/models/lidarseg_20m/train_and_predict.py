#!/usr/bin/env python3
"""20 m Lidar 6-channel U-Net trainer & 8-way dihedral TTA out-of-fold predictor (`L4` and off-flat `Loff4`)."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from gems_repro.config import DataPaths
from gems_repro.features.geomorphic_masks import compute_flat_and_interior_masks
from gems_repro.io_utils import read_known
from gems_repro.models.faultseg_100m.unet import UNet, gauss_blur

RES = 20.0
CELLS = 5
BLOCK100 = 256
DOG_M = (40.0, 120.0, 360.0, 1080.0)
DOG_SCALE = (1.25, 4.0, 12.0, 36.0)
IN_CH = len(DOG_M) + 2
PAD = 96
POS, NEG = 1, 2


def fold_map100(shape: tuple[int, int], k: int = 4) -> np.ndarray:
    r, c = np.indices(shape)
    return (((r // BLOCK100) * 7919 + (c // BLOCK100) * 104729) % k).astype("int8")


def terrain_channels(z: torch.Tensor, valid: torch.Tensor, res: float = RES) -> torch.Tensor:
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        chans = [torch.asinh((z - gauss_blur(z, m / res)) / s) for m, s in zip(DOG_M, DOG_SCALE)]
        zp = F.pad(z, (1, 1, 1, 1), mode="replicate")
        gx = (zp[:, :, 1:-1, 2:] - zp[:, :, 1:-1, :-2]) / (2.0 * res)
        gy = (zp[:, :, 2:, 1:-1] - zp[:, :, :-2, 1:-1]) / (2.0 * res)
        chans.append(torch.log1p(10.0 * torch.sqrt(gx ** 2 + gy ** 2)))
        chans.append(valid.float())
        return torch.cat(chans, 1) * valid.float()


class LidarData20m:
    def __init__(self, elev20_path: Path, ef100: np.ndarray, folds: int = 4, ignore_cells: float = 3.0, no_label_mask: np.ndarray | None = None):
        self.elev = np.load(elev20_path, mmap_mode="r")
        self.H100, self.W100 = ef100.shape
        self.H, self.W = self.elev.shape
        assert (self.H, self.W) == (self.H100 * CELLS, self.W100 * CELLS)
        self.known, self.inside = ef100 == 1, ef100 >= 0
        dist = ndi.distance_transform_edt(~self.known)
        self.ignore = (dist > 0) & (dist <= ignore_cells)
        self.unlabelled = (self.known & no_label_mask) if no_label_mask is not None else np.zeros(ef100.shape, bool)
        self.cov = np.zeros(ef100.shape, "float32")
        for r in range(0, self.H100, 373):
            e = np.asarray(self.elev[r * CELLS:min(r + 373, self.H100) * CELLS]) > 0
            self.cov[r:r + 373] = e.reshape(-1, CELLS, self.W100, CELLS).mean(axis=(1, 3))
        self.fm = fold_map100(ef100.shape, folds)
        self.folds = folds
        self.pos = self.known & self.inside & ~self.unlabelled
        self.neg = self.inside & ~self.known & ~self.ignore
        self.code = (self.pos * POS + self.neg * NEG + (self.fm.astype("uint8") << 2)).astype("uint8")

    def window(self, r0: int, c0: int, h: int, w: int, pad: int = PAD):
        ra, rb, ca, cb = r0 - pad, r0 + h + pad, c0 - pad, c0 + w + pad
        out = np.zeros((rb - ra, cb - ca), "uint16")
        sa, sb, ta, tb = max(ra, 0), min(rb, self.H), max(ca, 0), min(cb, self.W)
        if sb > sa and tb > ta:
            out[sa - ra:sb - ra, ta - ca:tb - ca] = self.elev[sa:sb, ta:tb]
        valid = out > 0
        z = out.astype("float32") * 0.1
        med = float(np.median(z[valid])) if valid.any() else 0.0
        z = np.where(valid, z - med, 0.0).astype("float32")
        return z, valid

    def labels(self, r0: int, c0: int, h: int, w: int) -> np.ndarray:
        rr = np.clip(np.arange(r0, r0 + h) // CELLS, 0, self.H100 - 1)
        cc = np.clip(np.arange(c0, c0 + w) // CELLS, 0, self.W100 - 1)
        return self.code[np.ix_(rr, cc)]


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


def train_and_predict_seed(
    data: LidarData20m,
    run_dir: Path,
    *,
    seed: int = 0,
    steps: int = 3000,
    base: int = 24,
    crop: int = 512,
    batch: int = 8,
    lr: float = 2e-3,
    pos_weight: float = 8.0,
    tta: int = 8,
    tile: int = 640,
    margin: int = 128,
) -> Path:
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
            rng = np.random.default_rng([seed, f])
            torch.manual_seed(seed * 10 + f)
            v = data.cov >= 0.5
            pr, pc = np.nonzero(data.pos & v & (data.fm != f))
            gr, gc = np.nonzero(data.inside & v & (data.fm != f))
            model = UNet(IN_CH, base).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
            scaler = torch.amp.GradScaler(enabled=amp)
            model.train()
            for _step in range(1, steps + 1):
                zb, vb, cb = [], [], []
                for _ in range(batch):
                    if len(pr) and rng.random() < 0.5:
                        j = rng.integers(len(pr))
                        r0 = pr[j] * CELLS + 2 - rng.integers(crop // 4, 3 * crop // 4)
                        c0 = pc[j] * CELLS + 2 - rng.integers(crop // 4, 3 * crop // 4)
                    else:
                        j = rng.integers(len(gr))
                        r0 = gr[j] * CELLS + 2 - crop // 2
                        c0 = gc[j] * CELLS + 2 - crop // 2
                    r0, c0 = int(np.clip(r0, 0, data.H - crop)), int(np.clip(c0, 0, data.W - crop))
                    z, val = data.window(r0, c0, crop, crop)
                    code = data.labels(r0, c0, crop, crop)
                    rot = int(rng.integers(4))
                    if rng.random() < 0.5:
                        z, val, code = z[:, ::-1], val[:, ::-1], code[:, ::-1]
                    z, val, code = np.rot90(z, rot), np.rot90(val, rot), np.rot90(code, rot)
                    zb.append(np.ascontiguousarray(z))
                    vb.append(np.ascontiguousarray(val))
                    cb.append(np.ascontiguousarray(code))
                zt = torch.from_numpy(np.stack(zb)).to(dev)[:, None]
                vt = torch.from_numpy(np.stack(vb)).to(dev)[:, None]
                x = terrain_channels(zt, vt, RES)[:, :, PAD:-PAD, PAD:-PAD]
                c_t = torch.from_numpy(np.stack(cb)).to(dev).long()
                vin = vt[:, 0, PAD:-PAD, PAD:-PAD]
                in_fold = vin & ((c_t >> 2) != f)
                y = (in_fold & ((c_t & POS) > 0)).float()
                w = y * pos_weight + (in_fold & ((c_t & NEG) > 0)).float()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=amp):
                    lg = model(x)[:, 0].float()
                    loss = (F.binary_cross_entropy_with_logits(lg, y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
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
                        z, val = data.window(r0 - margin, c0 - margin, h + 2 * margin, w + 2 * margin)
                        zt = torch.from_numpy(z).to(dev)[None, None]
                        vt = torch.from_numpy(val).to(dev)[None, None]
                        x = terrain_channels(zt, vt, RES)[:, :, PAD:-PAD, PAD:-PAD]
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
        print(f"  LidarSeg-20m fold {f} complete ({time.time() - t0:.0f}s)", flush=True)

    out_max = run_dir / "oof_logit_100m_max.npy"
    np.save(out_max, mx)
    np.save(run_dir / "oof_logit_100m_mean.npy", mn)
    return out_max


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--mode", choices=["l4", "offflat", "both"], default="both")
    args = ap.parse_args()

    paths = DataPaths.from_root(args.data_dir)
    import rasterio
    with rasterio.open(paths.existing_faults_tif) as s:
        ef = s.read(1)

    if args.mode in ("l4", "both"):
        data_l4 = LidarData20m(paths.elev20_dm_npy, ef)
        l4_dir = paths.models_dir / "lidarseg_l4"
        runs = ["gpu01", "gpu01_seed1", "gpu01_seed2", "gpu01_seed3"]
        oofs = [train_and_predict_seed(data_l4, l4_dir / r, seed=i) for i, r in enumerate(runs)]
        ens = np.nanmean([np.load(p).astype(np.float64) for p in oofs], axis=0).astype(np.float32)
        np.save(paths.oof_l4_max_npy, ens)
        print(f"Saved 4-seed L4 OOF max logit -> {paths.oof_l4_max_npy}")

    if args.mode in ("offflat", "both"):
        _, _, flat_cls = compute_flat_and_interior_masks(paths.existing_faults_tif, paths.geodawn_features_tif)
        data_off = LidarData20m(paths.elev20_dm_npy, ef, no_label_mask=flat_cls)
        off_dir = paths.models_dir / "lidarseg_offflat"
        runs = [f"offflat_seed{i}" for i in range(4)]
        oofs = [train_and_predict_seed(data_off, off_dir / r, seed=i) for i, r in enumerate(runs)]
        ens = np.nanmean([np.load(p).astype(np.float64) for p in oofs], axis=0).astype(np.float32)
        np.save(paths.oof_off4_max_npy, ens)
        print(f"Saved 4-seed Loff4 OOF max logit -> {paths.oof_off4_max_npy}")


if __name__ == "__main__":
    main()
