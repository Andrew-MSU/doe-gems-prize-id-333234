"""The lidar scarp model: terrain channels from elevation, a U-Net, and the partial-label loss.

Output is one logit per pixel: "the centre line of a fault scarp runs through here".
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ONLINE_ID0 = 30000
DOG_M = (8.0, 24.0, 72.0, 216.0)        # smoothing lengths for local relief, metres
DOG_SCALE = (0.25, 0.75, 2.5, 8.0)      # metres of relief that count as "one unit" at each length
IN_CH = len(DOG_M) + 2


def gauss_blur(x, sigma):
    """Gaussian blur of (B,1,H,W); large sigmas are done on a coarser copy."""
    if sigma > 6:
        f = int(2 ** math.floor(math.log2(sigma / 3)))
        xs = F.avg_pool2d(x, f, ceil_mode=True, count_include_pad=False)
        xs = gauss_blur(xs, sigma / f)
        return F.interpolate(xs, size=x.shape[-2:], mode="bilinear", align_corners=False)
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def terrain_channels(z, valid, res):
    """(B,1,H,W) elevation in metres and a validity mask -> (B,IN_CH,H,W) inputs.

    Local relief at four lengths (elevation minus its own blur), slope, and the mask. None depends on
    absolute elevation, sun angle or orientation, so rotations and flips of the window are exact.
    """
    # Always in float32: half precision resolves elevation to about half a metre, which would erase
    # exactly the small scarps this is for. Mixed-precision training wraps the network only.
    with torch.autocast(z.device.type, enabled=False):
        z = z.float()
        chans = []
        for m, s in zip(DOG_M, DOG_SCALE):
            chans.append(torch.asinh((z - gauss_blur(z, m / res)) / s))
        zp = F.pad(z, (1, 1, 1, 1), mode="replicate")
        gx = (zp[:, :, 1:-1, 2:] - zp[:, :, 1:-1, :-2]) / (2 * res)
        gy = (zp[:, :, 2:, 1:-1] - zp[:, :, :-2, 1:-1]) / (2 * res)
        chans.append(torch.log1p(10 * torch.sqrt(gx ** 2 + gy ** 2)))
        chans.append(valid.float())
        x = torch.cat(chans, 1)
        return x * valid.float()


def norm(ch):
    return nn.GroupNorm(4 if ch < 32 else 8, ch)


class Block(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.n1 = norm(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.n2 = norm(ch)

    def forward(self, x):
        y = F.silu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.silu(x + y)


class UNet(nn.Module):
    def __init__(self, in_ch=IN_CH, base=32):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8, base * 12]
        self.stem = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1, bias=False), norm(base), nn.SiLU())
        self.enc = nn.ModuleList([Block(c) for c in chs[:-1]])
        self.down = nn.ModuleList([nn.Sequential(nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1, bias=False),
                                                 norm(chs[i + 1]), nn.SiLU()) for i in range(4)])
        self.mid = nn.Sequential(Block(chs[-1]), Block(chs[-1], 2), Block(chs[-1], 4))
        self.red = nn.ModuleList([nn.Sequential(nn.Conv2d(chs[i + 1] + chs[i], chs[i], 3, padding=1, bias=False),
                                                norm(chs[i]), nn.SiLU()) for i in range(4)])
        self.dec = nn.ModuleList([Block(c) for c in chs[:-1]])
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for e, d in zip(self.enc, self.down):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = self.mid(x)
        for i in (3, 2, 1, 0):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](self.red[i](torch.cat([x, skips[i]], 1)))
        return self.head(x)


DEFAULT_W = {"core": 1.0, "core_pos": 4.0, "flank": 0.5, "reject": 0.7, "moved": 0.5, "bg": 0.5, "bg_hard": 0.5,
             "zone": 0.05, "mil_online": 0.5, "mil_known": 0.3, "known_keep": 0.6}


def scarp_loss(logit, tgt, cls, seg, seg_full_count=None, w=None):
    """Partial-label loss. logit (B,1,H,W); tgt float (B,H,W) in [0,1]; cls, seg integer (B,H,W).

    Pixels with cls 0 carry no loss. Each term is averaged over its own pixels, so scarce drawn lines
    are not drowned by background. Zones (cls 6) only ask for one scarp somewhere inside each zone:
    the highest 5x5-averaged logit in the zone is pushed up, and the zone as a whole is held sparse.
    Mapped-fault zones are noisy (many mapped faults have no scarp), so only the best-scoring share
    of them (`known_keep`) is pushed each step.
    """
    w = {**DEFAULT_W, **(w or {})}
    lg = logit[:, 0].float()
    parts = {}
    total = lg.new_zeros(())

    def add(name, value, weight):
        nonlocal total
        parts[name] = float(value.detach())
        total = total + weight * value

    m = cls == 1
    if m.any():
        t = tgt[m]
        l = F.binary_cross_entropy_with_logits(lg[m], t, reduction="none")
        wt = 1 + w["core_pos"] * t
        add("core", (l * wt).sum() / wt.sum(), w["core"])
    for code, name in ((2, "flank"), (3, "reject"), (4, "moved")):
        m = cls == code
        if m.any():
            add(name, F.softplus(lg[m]).mean(), w[name])
    m = cls == 5
    if m.any():
        l = F.softplus(lg[m])
        add("bg", l.mean(), w["bg"])
        k = max(1, int(0.02 * l.numel()))
        add("bg_hard", l.topk(k).values.mean(), w["bg_hard"])
    m = cls == 6
    if m.any():
        add("zone", F.softplus(lg[m]).mean(), w["zone"])
        B = lg.shape[0]
        sm = F.avg_pool2d(lg[:, None], 5, stride=1, padding=2)[:, 0]
        ids = (seg.long() + 65536 * torch.arange(B, device=lg.device).view(B, 1, 1))[m]
        mx = torch.full((B * 65536,), -1e4, device=lg.device, dtype=sm.dtype).scatter_reduce(0, ids, sm[m], "amax", include_self=True)
        cnt = torch.zeros(B * 65536, device=lg.device).scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.float))
        keep = cnt > 0
        if seg_full_count is not None:       # zones the crop cut in half may have lost their scarp
            keep &= cnt >= 0.6 * seg_full_count
        local = torch.arange(B * 65536, device=lg.device) % 65536
        on = keep & (local >= ONLINE_ID0)
        kn = keep & (local < ONLINE_ID0) & (local > 0)
        if on.any():
            add("mil_online", F.softplus(-mx[on]).mean(), w["mil_online"])
        if kn.any():
            v = mx[kn]
            k = max(1, int(round(w["known_keep"] * v.numel())))
            add("mil_known", F.softplus(-v.topk(k).values).mean(), w["mil_known"])
    return total, parts
