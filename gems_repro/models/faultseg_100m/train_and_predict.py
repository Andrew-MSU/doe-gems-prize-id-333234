#!/usr/bin/env python3
"""100 m GeoDAWN + DEM 32-channel stack builder, 4-fold 25.6-km block-CV trainer, and 8-way TTA predictor."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from gems_repro.config import DataPaths
from gems_repro.models.faultseg_100m.unet import UNet

BLOCK = 256


def fold_map(shape: tuple[int, int], k: int = 4) -> np.ndarray:
    r, c = np.indices(shape)
    return (((r // BLOCK) * 7919 + (c // BLOCK) * 104729) % k).astype("int8")


def _robust(x: np.ndarray, valid: np.ndarray, clip: float = 6.0) -> np.ndarray:
    v = x[valid & np.isfinite(x)]
    med = np.median(v)
    lo, hi = np.percentile(v, [16, 84])
    s = max((hi - lo) / 2.0, 1e-9)
    out = np.clip((x - med) / s, -clip, clip)
    out[~np.isfinite(out)] = 0.0
    return out.astype("float32")


def build_stack_100m(contest_tif: Path, dem_tif: Path, known_tif: Path, out_dir: Path) -> None:
    """Assemble the 32-channel rotation-invariant 100 m GeoDAWN + DEM/Lidar feature stack."""
    with rasterio.open(known_tif) as s:
        k = s.read(1)
    valid = k >= 0
    chans, names = [], []
    with rasterio.open(contest_tif) as s:
        for i in range(1, s.count + 1):
            x = s.read(i).astype("float32")
            x[x < -1e30] = np.nan
            chans.append(_robust(x, valid))
            names.append((s.descriptions[i - 1] or f"band{i}").split(" - ")[0])
    with rasterio.open(dem_tif) as s:
        d = {n: s.read(i + 1).astype("float32") for i, n in enumerate(s.descriptions)}
    z = d["elev_mean"]
    z = np.where(np.isfinite(z), z, np.nanmedian(z))
    for sig in (1, 2, 4, 8, 16, 32):
        r = z - ndi.gaussian_filter(z, sig, mode="nearest")
        scale = 3.0 * np.median(np.abs(r[valid])) + 1e-6
        chans.append(np.arcsinh(r / scale).astype("float32"))
        names.append(f"relief_{sig * 100}m")
    gy, gx = np.gradient(z, 100.0)
    chans.append(np.log1p(10.0 * np.hypot(gx, gy)).astype("float32")); names.append("slope_100m")
    chans.append(np.log1p(10.0 * np.nan_to_num(d["slope_mean"])).astype("float32")); names.append("slope_fine_mean")
    chans.append(np.log1p(np.nan_to_num(d["sb_max"]) / 0.002).astype("float32")); names.append("break_max")
    chans.append(np.log1p(np.nan_to_num(d["sb_p90"]) / 0.002).astype("float32")); names.append("break_p90")
    chans.append(np.nan_to_num(d["sb_rank"], nan=0.5).astype("float32")); names.append("break_rank")
    chans.append((d["src"] == 1).astype("float32")); names.append("is_lidar")
    chans.append(valid.astype("float32")); names.append("inside_boundary")
    X = np.stack(chans)
    X[:, ~valid] = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "stack.npy", X)
    (out_dir / "channels.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "masks.npz", scored=valid & (k != 1), known=k == 1, valid=valid)


@torch.no_grad()
def predict_tile_tta(model: UNet, x: torch.Tensor, n_tta: int = 8) -> np.ndarray:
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
        lg = model(y).float()[0, 0]
        lg = lg[:lg.shape[0] - ph if ph else None, :lg.shape[1] - pw if pw else None]
        if flip:
            lg = lg.flip(-1)
        acc += torch.rot90(lg, -k, (-2, -1))
    return (acc / n_tta).cpu().numpy()


def train_and_predict_run(
    stack_dir: Path,
    run_dir: Path,
    *,
    seed: int = 0,
    steps: int = 1500,
    base: int = 16,
    crop: int = 192,
    batch: int = 8,
    lr: float = 2e-3,
    pos_weight: float = 8.0,
    drop_channels: str = "",
    tta: int = 8,
) -> Path:
    """Train 4 spatial folds and write `oof_logit_tta.npy` + `model_fold0..3.pt`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    names = json.loads((stack_dir / "channels.json").read_text(encoding="utf-8"))
    X_np = np.load(stack_dir / "stack.npy")
    drop = set(filter(None, drop_channels.split(",")))
    keep = [i for i, n in enumerate(names) if n not in drop]
    chan_names = [names[i] for i in keep]
    X = torch.from_numpy(X_np[keep])

    m = np.load(stack_dir / "masks.npz")
    known, valid = m["known"], m["valid"]
    H, W = known.shape
    d = ndi.distance_transform_edt(~known)
    pos = known & valid
    neg = valid & (d > 1.5)
    fm = fold_map((H, W), 4)
    Y = torch.from_numpy(pos.astype("float32"))
    Wt = torch.from_numpy((pos * pos_weight + neg * 1.0).astype("float32"))

    run_dir.mkdir(parents=True, exist_ok=True)
    oof = np.full((H, W), np.nan, "float32")
    t0 = time.time()

    for f in range(4):
        ckpt_p = run_dir / f"model_fold{f}.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model = UNet(ck["in_ch"], ck["base"]).to(dev)
            model.load_state_dict(ck["state"])
        else:
            pr, pc = np.nonzero(pos & (fm != f))
            vr, vc = np.nonzero(valid & (fm != f))
            model = UNet(X.shape[0], base).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
            scaler = torch.amp.GradScaler(enabled=amp)
            model.train()
            for _step in range(1, steps + 1):
                xb, yb, wb = [], [], []
                for _ in range(batch):
                    if rng.random() < 0.5:
                        j = rng.integers(len(pr))
                        r0, c0 = pr[j] - rng.integers(crop // 4, 3 * crop // 4), pc[j] - rng.integers(crop // 4, 3 * crop // 4)
                    else:
                        j = rng.integers(len(vr))
                        r0, c0 = vr[j] - crop // 2, vc[j] - crop // 2
                    r0, c0 = int(np.clip(r0, 0, H - crop)), int(np.clip(c0, 0, W - crop))
                    x_c = X[:, r0:r0 + crop, c0:c0 + crop]
                    y_c = Y[r0:r0 + crop, c0:c0 + crop]
                    w_c = Wt[r0:r0 + crop, c0:c0 + crop]
                    rot = int(rng.integers(4))
                    if rng.random() < 0.5:
                        x_c, y_c, w_c = x_c.flip(-1), y_c.flip(-1), w_c.flip(-1)
                    if rot:
                        x_c = torch.rot90(x_c, rot, (-2, -1))
                        y_c = torch.rot90(y_c, rot, (-2, -1))
                        w_c = torch.rot90(w_c, rot, (-2, -1))
                    xb.append(x_c); yb.append(y_c); wb.append(w_c)
                xt = torch.stack(xb).to(dev)
                yt = torch.stack(yb).to(dev)
                wt = torch.stack(wb).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=amp):
                    lg = model(xt)[:, 0]
                    loss = (F.binary_cross_entropy_with_logits(lg, yt, reduction="none") * wt).sum() / wt.sum().clamp(min=1.0)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            torch.save({"in_ch": X.shape[0], "base": base, "channels": chan_names, "state": model.cpu().state_dict()}, ckpt_p)
            model.to(dev)

        model.eval()
        margin = 64
        for r0 in range(0, H, BLOCK):
            for c0 in range(0, W, BLOCK):
                if fm[r0, c0] != f or not valid[r0:r0 + BLOCK, c0:c0 + BLOCK].any():
                    continue
                r1, c1 = min(r0 + BLOCK, H), min(c0 + BLOCK, W)
                ra, ca, rb, cb = max(r0 - margin, 0), max(c0 - margin, 0), min(r1 + margin, H), min(c1 + margin, W)
                x_t = X[:, ra:rb, ca:cb][None].to(dev)
                lg = predict_tile_tta(model, x_t, tta)
                oof[r0:r1, c0:c1] = lg[r0 - ra:r1 - ra, c0 - ca:c1 - ca]
        print(f"  FaultSeg-100m fold {f} complete ({time.time() - t0:.0f}s)", flush=True)

    out_oof = run_dir / "oof_logit_tta.npy"
    np.save(out_oof, oof)
    return out_oof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default="./work/faultseg_100m")
    ap.add_argument("--seeds", type=int, default=12, help="Number of all16 + local16 seed pairs to train")
    args = ap.parse_args()

    paths = DataPaths.from_root(args.data_dir)
    wdir = Path(args.work_dir)
    stack_dir = wdir / "stack"
    if not (stack_dir / "stack.npy").exists():
        build_stack_100m(paths.geodawn_features_tif, paths.demlidar_100m_tif, paths.existing_faults_tif, stack_dir)

    geodawn_19 = ",".join(json.loads((stack_dir / "channels.json").read_text(encoding="utf-8"))[:19])
    oof_paths = []
    for s in range(args.seeds):
        oof_paths.append(train_and_predict_run(stack_dir, wdir / f"pc_seed{s}" / "all16", seed=100 + s))
        oof_paths.append(train_and_predict_run(stack_dir, wdir / f"pc_seed{s}" / "local16", seed=200 + s, drop_channels=geodawn_19))

    ens = np.mean([np.load(p).astype(np.float64) for p in oof_paths], axis=0).astype(np.float32)
    paths.oof_pc27_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(paths.oof_pc27_npy, ens)
    print(f"Saved ensemble OOF map -> {paths.oof_pc27_npy}")


if __name__ == "__main__":
    main()
