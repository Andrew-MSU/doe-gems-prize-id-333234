#!/usr/bin/env python3
"""Train the lidar scarp model on a window store and score held-out reviewed candidates.

Held-out check (spatial fold --val-fold; -1 trains on everything and scores nothing held out):
  placement   for candidates the reviewer redrew: how far the model's track lands from his line,
              against leaving the candidate where it was
  verdict     does the model's evidence along a candidate separate accepted from rejected ones (AUC)

  python scripts/scarpnet/train.py --store ./data/work/store8m --labels data/scarpnet/labels \
      --out data/scarpnet/runs/proto --val-fold 0 --steps 1500 --base 12 --crop 256 --batch 8
"""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lines import best_track, sample_corridor, stations, target_offsets  # noqa: E402
from model import IN_CH, UNet, scarp_loss, terrain_channels  # noqa: E402

KIND_P = {"precise": 0.32, "online": 0.12, "reject": 0.16, "known": 0.25, "background": 0.15}


class Store:
    def __init__(self, path):
        self.meta = json.load(open(os.path.join(path, "windows.json")))
        self.res, self.n = self.meta["res"], self.meta["n"]
        self.arr = {k: np.load(os.path.join(path, k + ".npy"), mmap_mode="r") for k in ("elev", "tgt", "cls", "seg", "lfold")}
        self.eval_dir = os.path.join(path, "eval")

    def batch(self, idx):
        idx = np.sort(idx)
        out = {k: torch.from_numpy(np.stack([np.asarray(v[i]) for i in idx]).astype("float32" if k == "elev" else "int32")) for k, v in self.arr.items()}
        return out


def sampler(store, val_fold, rng):
    by = {}
    for i, w in enumerate(store.meta["windows"]):
        if w["fold"] == val_fold or w["cover"] < 0.5:
            continue
        by.setdefault(w["kind"], []).append(i)
    kinds = [k for k in KIND_P if by.get(k)]
    p = np.array([KIND_P[k] for k in kinds])
    p /= p.sum()

    def draw(b):
        ks = rng.choice(len(kinds), b, p=p)
        return np.array([rng.choice(by[kinds[k]]) for k in ks])
    return draw, {k: len(by.get(k, [])) for k in KIND_P}


def augment(b, crop, val_fold, dev, gen):
    """Random rotation, flip and small shift of a batch of windows, cut to crop x crop. Returns
    elevation, validity, target, class map, zone map and the full-window pixel count of every zone."""
    z, tgt, cls, seg, lf = (b[k].to(dev) for k in ("elev", "tgt", "cls", "seg", "lfold"))
    B, n = z.shape[0], z.shape[-1]
    if val_fold >= 0:                       # blank labels that came from held-out lines
        held = lf == val_fold
        cls = torch.where(held, torch.zeros_like(cls), cls)
        seg = torch.where(held, torch.zeros_like(seg), seg)
    valid = torch.isfinite(z)
    med = torch.nanmedian(z.view(B, -1), 1).values.nan_to_num(0.0).view(B, 1, 1)
    z = torch.where(valid, z, med) - med
    ids = seg.long() + 65536 * torch.arange(B, device=dev).view(B, 1, 1)
    full = torch.zeros(B * 65536, device=dev).scatter_add_(0, ids.view(-1), torch.ones(ids.numel(), device=dev))
    th = torch.rand(B, generator=gen, device=dev) * 2 * math.pi
    flip = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    s = crop / n
    room = max(0.0, 1 - s * math.sqrt(2))
    shift = (torch.rand(B, 2, generator=gen, device=dev) * 2 - 1) * room
    A = torch.zeros(B, 2, 3, device=dev)
    A[:, 0, 0], A[:, 0, 1] = s * torch.cos(th) * flip, -s * torch.sin(th)
    A[:, 1, 0], A[:, 1, 1] = s * torch.sin(th) * flip, s * torch.cos(th)
    A[:, :, 2] = shift
    grid = F.affine_grid(A, (B, 1, crop, crop), align_corners=False)
    zc = F.grid_sample(z[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)
    tc = F.grid_sample(tgt[:, None].float() / 255.0, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    lab = torch.stack([cls.float(), seg.float(), valid.float()], 1)
    lc = F.grid_sample(lab, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    cc, sc, vc = lc[:, 0].long(), lc[:, 1].long(), lc[:, 2] > 0.5
    cc = torch.where(vc, cc, torch.zeros_like(cc))
    sc = torch.where(cc == 6, sc, torch.zeros_like(sc))
    return zc, vc[:, None], tc, cc, sc, full


@torch.no_grad()
def predict_box(model, z, res, dev, amp):
    """Logits for one elevation array (H, W), any size."""
    zt = torch.from_numpy(z).to(dev)[None, None]
    valid = torch.isfinite(zt)
    med = torch.nanmedian(zt).nan_to_num(0.0)
    zt = torch.where(valid, zt, med) - med
    H, W = zt.shape[-2:]
    ph, pw = (-H) % 16, (-W) % 16
    if ph or pw:
        zt = F.pad(zt, (0, pw, 0, ph), mode="replicate")
        valid = F.pad(valid, (0, pw, 0, ph), value=False)
    with torch.autocast(dev.type, enabled=amp):
        lg = model(terrain_channels(zt, valid, res))
    lg = lg.float()[0, 0, :H, :W]
    lg[~valid[0, 0, :H, :W]] = float("nan")
    return lg.cpu().numpy()


def evaluate(model, store, lines, val_fold, dev, amp, reach=600.0, dt=10.0, everything=False):
    """Score held-out reviewed candidates. Returns (summary dict, per-candidate rows)."""
    from sklearn.metrics import roc_auc_score
    by = {l["id"]: l for l in lines}
    offs = np.arange(-reach, reach + 1e-6, dt)
    near = np.abs(offs) <= 150
    rows = []
    model.eval()
    for l in lines:
        if l["kind"] not in ("online", "moved_from", "reject", "unsure"):
            continue
        if not everything and l["fold"] != val_fold:
            continue
        p = os.path.join(store.eval_dir, l["id"] + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        lg = predict_box(model, d["elev"], float(d["res"]), dev, amp)
        st, nv = stations(l["xy"], 25.0)
        if len(st) < 4:
            continue
        S = sample_corridor(lg, float(d["x0"]), float(d["y1"]), float(d["res"]), st, nv, offs)
        if np.isfinite(S).mean() < 0.5:
            continue
        r = {"id": l["id"], "strand": l.get("strand"), "kind": l["kind"], "fold": l["fold"], "source": l.get("source"),
             "stations": len(st), "score_max150": float(np.nanmean(np.nanmax(np.where(near[None, :], S, np.nan), axis=1))),
             "score_centre": float(np.nanmean(S[:, len(offs) // 2]))}
        for prior in (0.0, 0.25, 0.5, 1.0):
            trk = best_track(S, offs, prior=prior)
            j = np.clip(np.searchsorted(offs, trk), 0, len(offs) - 1)
            r[f"track_score_p{prior}"] = float(np.nanmean(S[np.arange(len(trk)), j]))
            r[f"shift_p{prior}"] = float(np.median(np.abs(trk)))
            if l["kind"] == "moved_from":
                t = target_offsets(st, nv, offs, by[l["redraw"]]["xy"])
                ok = np.isfinite(t)
                if ok.sum() >= 4:
                    r["stay_m"] = float(np.median(np.abs(t[ok])))
                    r[f"err_p{prior}"] = float(np.median(np.abs(trk[ok] - t[ok])))
        rows.append(r)
    model.train()
    out = {"n": len(rows)}
    if not rows:
        return out, rows
    import pandas as pd
    R = pd.DataFrame(rows)
    mv = R[(R.kind == "moved_from") & R.get("stay_m", pd.Series(dtype=float)).notna()] if "stay_m" in R else R.iloc[:0]
    if len(mv):
        out["moved_n"] = int(len(mv))
        out["stay_median_m"] = float(mv.stay_m.median())
        out["stay_within50"] = float((mv.stay_m <= 50).mean())
        out["stay_within100"] = float((mv.stay_m <= 100).mean())
        for prior in (0.0, 0.25, 0.5, 1.0):
            e = mv[f"err_p{prior}"]
            out[f"placed_median_m_p{prior}"] = float(e.median())
            out[f"placed_within50_p{prior}"] = float((e <= 50).mean())
            out[f"placed_within100_p{prior}"] = float((e <= 100).mean())
    on = R[R.kind == "online"]
    if len(on):
        out["online_n"] = int(len(on))
        for prior in (0.0, 0.25, 0.5, 1.0):
            out[f"online_shift_median_m_p{prior}"] = float(on[f"shift_p{prior}"].median())
    dec = R[R.kind.isin(["online", "moved_from", "reject"])]
    y = (dec.kind != "reject").astype(int)
    if y.nunique() == 2:
        for c in ("score_max150", "score_centre", "track_score_p0.25"):
            out[f"auc_accept_vs_reject_{c}"] = float(roc_auc_score(y, dec[c]))
        out["mean_score_accept"] = float(dec[y == 1]["score_max150"].mean())
        out["mean_score_reject"] = float(dec[y == 0]["score_max150"].mean())
    un = R[R.kind == "unsure"]
    if len(un):
        out["mean_score_unsure"] = float(un["score_max150"].mean())
    return out, rows


def run(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    store = Store(cfg["store"])
    lines = json.load(open(os.path.join(cfg["labels"], "labels.json")))["lines"]
    draw, counts = sampler(store, cfg["val_fold"], rng)
    print("device", dev, "| windows by kind", counts, "| res", store.res, "m | window", store.n, "px | crop", cfg["crop"], flush=True)
    model = UNet(IN_CH, cfg["base"]).to(dev)
    if amp:
        model = model.to(memory_format=torch.channels_last)
    print("parameters:", f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)
    os.makedirs(cfg["out"], exist_ok=True)

    q = queue.Queue(maxsize=4)

    def feeder():
        for _ in range(cfg["steps"]):
            q.put(store.batch(draw(cfg["batch"])))
    threading.Thread(target=feeder, daemon=True).start()

    t0, hist, run_parts = time.time(), [], {}
    model.train()
    for step in range(1, cfg["steps"] + 1):
        b = q.get()
        z, valid, tgt, cls, seg, full = augment(b, cfg["crop"], cfg["val_fold"], dev, gen)
        with torch.autocast(dev.type, enabled=amp):
            logit = model(terrain_channels(z, valid, store.res))
        loss, parts = scarp_loss(logit, tgt, cls, seg, full, cfg.get("weights"))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        for k, v in parts.items():
            run_parts.setdefault(k, []).append(v)
        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            avg = {k: round(float(np.mean(v)), 4) for k, v in run_parts.items()}
            run_parts = {}
            print(f"step {step}/{cfg['steps']}  {time.time() - t0:.0f} s  " + "  ".join(f"{k} {v}" for k, v in avg.items()), flush=True)
            hist.append({"step": step, **avg})
        if cfg["eval_every"] and (step % cfg["eval_every"] == 0 or step == cfg["steps"]) and cfg["val_fold"] >= 0:
            summ, rows = evaluate(model, store, lines, cfg["val_fold"], dev, amp)
            keys = ("n", "moved_n", "stay_median_m", "placed_median_m_p0.0", "placed_median_m_p0.25", "placed_within100_p0.25",
                    "stay_within100", "online_shift_median_m_p0.25", "auc_accept_vs_reject_score_max150", "auc_accept_vs_reject_track_score_p0.25")
            print("  held out: " + "  ".join(f"{k} {summ[k]:.3g}" for k in keys if k in summ), flush=True)
            hist.append({"step": step, "eval": summ})
    torch.save({"state": model.state_dict(), "cfg": cfg, "res": store.res, "in_ch": IN_CH}, os.path.join(cfg["out"], "model.pt"))
    final = {}
    if cfg["val_fold"] >= 0:
        final, rows = evaluate(model, store, lines, cfg["val_fold"], dev, amp)
        import pandas as pd
        pd.DataFrame(rows).to_csv(os.path.join(cfg["out"], "heldout_candidates.csv"), index=False)
    json.dump({"cfg": cfg, "history": hist, "final": final, "seconds": round(time.time() - t0)}, open(os.path.join(cfg["out"], "metrics.json"), "w"), indent=1)
    print("final held-out:", json.dumps(final, indent=1))
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    run({"store": a.store, "labels": a.labels, "out": a.out, "val_fold": a.val_fold, "steps": a.steps, "batch": a.batch,
         "crop": a.crop, "base": a.base, "lr": a.lr, "seed": a.seed, "log_every": a.log_every, "eval_every": a.eval_every})


if __name__ == "__main__":
    main()
