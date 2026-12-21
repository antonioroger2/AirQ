#!/usr/bin/env python3
"""landuse_v18.py - Kaggle version 18: architecture study for the Sentinel-2 land-use NO2 map.

Same data and rules as version 16 (land cells only, NO2, no weather / ERA5 / gas history / coordinates).

Architectures (all see only Sentinel-2 per-cell features; context is LEARNED by the network, not hand-made rings):
  lgbm_all  version 14 LightGBM on 330 features (hand-made 16-104 km rings)                      - reference
  cnn       dilated residual CNN over the whole feature raster (receptive field ~300 km),
            masked loss on training cells only, flip/rotate augmentation, 3-model ensemble
  edn       emission-dispersion network: per-cell MLP -> non-negative emission E,
            column = background + E * K, K = learned isotropic kernel (sum of Gaussians, 2.5-80 km).
            Additive, so several sources can exceed any single training value; kernel = learned spread length.
  ens       plain average of lgbm_all, cnn, edn (no fitted weights, so no optimism from stacking)
  geo_knn   location only - baseline

Tests: spatial block CV (22/44/88 km, 2-cell buffer), train Tamil Nadu -> test Karnataka/Kerala/Andhra (>= 20 km gap),
towns pred/true, range compression, and a shuffle check (feature vectors permuted across cells -> skill must collapse).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, s5p_target, cell_index, dilate, block_folds, r2, log
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within, Model, score

NEIGH = ["Karnataka", "Kerala", "Andhra Pradesh"]


# ----------------------------------------------------------------------------- networks
def build_nets():
    import torch, torch.nn as nn, torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, c, d, p):
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 3, padding=d, dilation=d); self.n1 = nn.GroupNorm(8, c)
            self.c2 = nn.Conv2d(c, c, 1); self.n2 = nn.GroupNorm(8, c); self.dp = nn.Dropout2d(p)

        def forward(self, x):
            h = F.gelu(self.n1(self.c1(x))); h = self.dp(h)
            return x + self.n2(self.c2(h))

    class CNN(nn.Module):
        def __init__(self, cin, c=48, p=0.15):
            super().__init__()
            self.inp = nn.Sequential(nn.Conv2d(cin, c, 1), nn.GELU(), nn.Dropout2d(p))
            self.blocks = nn.Sequential(*[Block(c, d, p) for d in (1, 2, 4, 8, 16, 1)])
            self.out = nn.Conv2d(c, 1, 1)

        def forward(self, x): return self.out(self.blocks(self.inp(x)))[:, 0]

    class EDN(nn.Module):
        def __init__(self, cin, c=48, sig=(0.5, 1, 2, 4, 8, 16), half=40):
            super().__init__()
            self.mlp = nn.Sequential(nn.Conv2d(cin, c, 1), nn.GELU(), nn.Dropout2d(0.1), nn.Conv2d(c, c, 1), nn.GELU(), nn.Conv2d(c, 1, 1))
            self.amp = nn.Parameter(torch.zeros(len(sig))); self.b = nn.Parameter(torch.tensor(0.0))
            yy, xx = torch.meshgrid(torch.arange(-half, half + 1.0), torch.arange(-half, half + 1.0), indexing="ij")
            r2_ = (yy ** 2 + xx ** 2)
            g = torch.stack([torch.exp(-r2_ / (2 * s * s)) for s in sig]); g = g / g.sum((1, 2), keepdim=True)
            self.register_buffer("g", g); self.half = half

        def kernel(self): return (F.softplus(self.amp)[:, None, None] * self.g).sum(0)

        def emission(self, x): return F.softplus(self.mlp(x))[:, 0]

        def forward(self, x):
            E = self.emission(x)
            col = F.conv2d(E[:, None], self.kernel()[None, None], padding=self.half)[:, 0]
            return torch.log(F.softplus(self.b) + col + 1e-4)

    return CNN, EDN


def train_net(kind, X, ylog, train_mask, seed, epochs=500, n_ens=3, val_frac=0.12, H=None, W=None, Xalt=None):
    """X: C x H x W float32 (standardised), ylog: H x W, train_mask: H x W bool. Returns prediction grid (and on Xalt)."""
    import torch
    torch.set_num_threads(4)
    CNN, EDN = build_nets()
    Xt = torch.tensor(X[None]); Xa = torch.tensor(Xalt[None]) if Xalt is not None else None
    yc = np.nanmedian(ylog[train_mask])
    Y = torch.tensor(np.nan_to_num(ylog - yc), dtype=torch.float32)          # centred: EDN works in units of the median column
    preds, preds_alt = [], []
    for e in range(n_ens):
        rng = np.random.default_rng(seed * 100 + e); torch.manual_seed(seed * 100 + e)
        # inner validation: random 8x8-cell blocks of the training area, for early stopping only
        bid = (np.arange(H)[:, None] // 8) * 1000 + np.arange(W)[None, :] // 8
        ub = np.unique(bid[train_mask]); vb = set(rng.choice(ub, max(1, int(len(ub) * val_frac)), replace=False))
        val = train_mask & np.isin(bid, list(vb)); fit = train_mask & ~dilate(val, 1)
        Mf = torch.tensor(fit); Mv = torch.tensor(val)
        if kind == "cnn": net = CNN(X.shape[0])
        else:
            net = EDN(X.shape[0])
            with torch.no_grad():
                net.b.fill_(float(np.log(np.expm1(0.5))))                      # background ~ half the median column
                net.amp.fill_(float(np.log(np.expm1(0.12))))                   # kernel mass ~0.7 x initial emission
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state, bad = 1e9, None, 0
        for ep in range(epochs):
            net.train(); k = int(rng.integers(4)); fl = bool(rng.integers(2))
            xi, yi, mi = torch.rot90(Xt, k, (2, 3)), torch.rot90(Y, k, (0, 1)), torch.rot90(Mf, k, (0, 1))
            if fl: xi, yi, mi = torch.flip(xi, (3,)), torch.flip(yi, (1,)), torch.flip(mi, (1,))
            p = net(xi)[0]
            loss = ((p - yi) ** 2)[mi].mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if ep % 5 == 0:
                net.eval()
                with torch.no_grad(): vl = float(((net(Xt)[0] - Y) ** 2)[Mv].mean())
                if vl < best - 1e-5: best, bad, best_state = vl, 0, {k_: v.clone() for k_, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 20: break
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            preds.append(net(Xt)[0].numpy() + yc)
            if Xa is not None: preds_alt.append(net(Xa)[0].numpy() + yc)
    return np.mean(preds, 0), (np.mean(preds_alt, 0) if Xa is not None else None), net


def main(a):
    os.makedirs(a.out, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    t0 = time.time()
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir)
    rows, cols_ = np.mgrid[:H, :W]
    lon = tf5.c + (cols_ + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    s2cells = np.zeros(H * W, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon, lat)
    tgt, nobs = s5p_target(a.s5p_dir, a.y0, a.y1, H, W)
    no2 = tgt[0].reshape(-1)
    landm = s2cells & (nobs[0].reshape(-1) >= a.min_obs) & (no2 > 0) & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8)
    valid2d = landm.reshape(H, W)
    ylog = np.where(valid2d, np.log(np.where(no2 > 0, no2, 1)).reshape(H, W), np.nan)
    vi = np.where(landm)[0]; y = np.log(no2[vi]); r_v = reg[vi]
    log(f"{len(vi)} land cells; regions {pd.Series(r_v).value_counts().to_dict()}")
    # raster input for the networks: LOCAL per-cell features only (both seasons + seasonal difference); context is learned
    s2_all = design_sets(feat)["s2_all"]
    local = [c for c in s2_all if not c.startswith(("r1_", "r3_", "r5_", "r9_"))]
    F_ = feat[local].values.astype(np.float32)
    has = s2cells.copy()                                                     # cells with Sentinel-2 (incl. sea, as context)
    mu = np.nanmean(F_[has], 0); sd = np.nanstd(F_[has], 0) + 1e-6
    Z = np.where(has[:, None], np.nan_to_num((F_ - mu) / sd), 0.0).astype(np.float32)
    X = np.concatenate([Z.T.reshape(len(local), H, W), has.reshape(1, H, W).astype(np.float32)], 0)
    perm = np.random.default_rng(7).permutation(np.where(has)[0])            # shuffle check: feature vectors moved between cells
    Zp = Z.copy(); Zp[np.where(has)[0]] = Z[perm]
    Xperm = np.concatenate([Zp.T.reshape(len(local), H, W), has.reshape(1, H, W).astype(np.float32)], 0)
    log(f"raster: {X.shape[0]} channels ({len(local)} local Sentinel-2 features + coverage mask)")
    Xl = feat[s2_all].values[vi]; Xg = feat[["lon", "lat"]].values[vi]
    # ------------------------------------------------------------------ 1. spatial block CV
    blk, shuf = [], []
    oof44 = {}
    for block in a.blocks:
        for seed in range(a.seeds):
            fold = block_folds(valid2d, H, W, block, 5, seed)
            P = {k: np.full(len(vi), np.nan) for k in ("geo_knn", "lgbm_all", "cnn", "edn")}
            Pp = {k: np.full(len(vi), np.nan) for k in ("cnn", "edn")}
            for f in range(5):
                te2d = (fold == f) & valid2d
                tr2d = valid2d & ~dilate(te2d, 2)
                te = te2d.reshape(-1)[vi]; trm = tr2d.reshape(-1)[vi]
                P["geo_knn"][te] = Model("geo_knn").fit(Xg[trm], y[trm]).predict(Xg[te])
                P["lgbm_all"][te] = Model("lgbm_all", seed=seed).fit(Xl[trm], y[trm]).predict(Xl[te])
                for k in ("cnn", "edn"):
                    g, gp, _ = train_net(k, X, ylog, tr2d, seed * 10 + f, a.epochs, a.n_ens, H=H, W=W,
                                         Xalt=Xperm if (seed == 0 and block == a.blocks[1]) else None)
                    P[k][te] = g.reshape(-1)[vi][te]
                    if gp is not None: Pp[k][te] = gp.reshape(-1)[vi][te]
            P["ens"] = (P["lgbm_all"] + P["cnn"] + P["edn"]) / 3
            for k, p in P.items():
                blk.append(dict(block_km=round(block * 5.5), seed=seed, model=k, **score(y, p)))
            if seed == 0 and block == a.blocks[1]:
                oof44 = P
                for k, p in Pp.items(): shuf.append(dict(model=k, R2_real=r2(y, P[k]), R2_shuffled_features=r2(y, p)))
            log(f"block {block * 5.5:.0f} km seed {seed}: " + " | ".join(f"{k} {r2(y, p):.3f}" for k, p in P.items())
                + f"  ({(time.time() - t0) / 60:.0f} min)")
    # ------------------------------------------------------------------ 2. train Tamil Nadu only -> neighbours
    tn2d = valid2d & (reg.reshape(H, W) == "Tamil Nadu"); tr = tn2d.reshape(-1)[vi]
    gap = dilate(tn2d, a.gap_cells).reshape(-1)[vi]
    PT = {"geo_knn": Model("geo_knn").fit(Xg[tr], y[tr]).predict(Xg),
          "lgbm_all": Model("lgbm_all").fit(Xl[tr], y[tr]).predict(Xl)}
    nets = {}
    for k in ("cnn", "edn"):
        g, _, net = train_net(k, X, ylog, tn2d, 99, a.epochs, a.n_ens, H=H, W=W); PT[k] = g.reshape(-1)[vi]; nets[k] = net
    PT["ens"] = (PT["lgbm_all"] + PT["cnn"] + PT["edn"]) / 3
    res, towns = [], []
    groups = {**{g: r_v == g for g in NEIGH}, "Karnataka+Kerala+Andhra": np.isin(r_v, NEIGH)}
    for g, base in groups.items():
        m = base & ~gap
        for k, p in PT.items(): res.append(dict(region=g, model=k, **score(y[m], p[m])))
    pos = {c: i for i, c in enumerate(vi)}
    for t, (x_, y_) in TOWNS.items():
        c, inn = cell_index(np.array([x_]), np.array([y_]), tf5, H, W)
        if not inn[0] or c[0] not in pos or r_v[pos[c[0]]] == "Tamil Nadu": continue
        i = pos[c[0]]; towns.append(dict(town=t, region=r_v[i], **{f"ratio_{k}": float(np.exp(p[i] - y[i])) for k, p in PT.items()}))
    # ------------------------------------------------------------------ 3. EDN interpretation (TN-trained)
    import torch
    edn = nets["edn"]
    with torch.no_grad():
        K = edn.kernel().numpy(); E = edn.emission(torch.tensor(X[None]))[0].numpy()
    rr = np.hypot(*np.meshgrid(np.arange(-edn.half, edn.half + 1), np.arange(-edn.half, edn.half + 1)))
    prof = pd.DataFrame({"radius_km": np.arange(0, 41) * 5.0, "kernel_weight": [K[(rr >= r - 0.5) & (rr < r + 0.5)].mean() for r in range(41)]})
    mass = np.array([K[rr <= r].sum() for r in range(41)]) / K.sum()
    prof["cumulative_share"] = mass
    r50 = float(prof.radius_km[np.argmax(mass >= 0.5)]); r90 = float(prof.radius_km[np.argmax(mass >= 0.9)])
    np.save(f"{a.out}/edn_emission_grid.npy", E); prof.to_csv(f"{a.out}/edn_kernel_profile.csv", index=False)
    # ------------------------------------------------------------------ outputs
    blk = pd.DataFrame(blk); res = pd.DataFrame(res)
    blk.to_csv(f"{a.out}/blockcv.csv", index=False); res.to_csv(f"{a.out}/transfer.csv", index=False)
    pd.DataFrame(towns).to_csv(f"{a.out}/towns.csv", index=False); pd.DataFrame(shuf).to_csv(f"{a.out}/shuffle_check.csv", index=False)
    pd.DataFrame({"cell": vi, "region": r_v, "y_log": y, **{f"oof44_{k}": p for k, p in oof44.items()},
                  **{f"TNonly_{k}": p for k, p in PT.items()}}).to_parquet(f"{a.out}/predictions.parquet")
    json.dump({"args": vars(a), "edn_kernel_r50_km": r50, "edn_kernel_r90_km": r90, "minutes": (time.time() - t0) / 60},
              open(f"{a.out}/run_args.json", "w"), indent=1)
    show = ["R2", "spearman", "median_abs_pct_err", "spread_ratio", "slope_pred_on_true", "top10_precision"]
    print("\n=== Spatial block CV on land cells (mean over seeds) ===")
    print(blk.groupby(["block_km", "model"])[show].mean().round(3).to_string())
    print("\n=== Shuffle check (44 km blocks): feature vectors permuted across cells ===\n", pd.DataFrame(shuf).round(3).to_string(index=False))
    print("\n=== Train Tamil Nadu only -> neighbours (>= 20 km gap) ===")
    print(res.set_index(["region", "model"])[show[:-1] + ["bias"]].round(3).to_string())
    print("\n=== Towns outside TN: predicted / true ===\n", pd.DataFrame(towns).round(3).to_string(index=False))
    print(f"\n=== EDN learned spread kernel: 50 % of influence within {r50:.0f} km, 90 % within {r90:.0f} km ===")
    print(prof.round(4).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v18")
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--min_obs", type=int, default=40); ap.add_argument("--gap_cells", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    main(ap.parse_args())
