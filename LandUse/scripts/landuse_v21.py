#!/usr/bin/env python3
"""landuse_v21.py - Kaggle version 21: land-cover TREND 2019-2023 -> NO2 trend, with a rainfall-robust annual land cover.

Why this design: versions 19 and 20 measured land-use change from Sentinel-2 reflectance indices (NDBI / NDVI
thresholds). Even with identical processing (Collection 1, version 20) the 2019 dry season looked far less green and
"more built" than 2023 (median built-up fraction 0.178 vs 0.055, NDVI 0.25 vs 0.37). The likely cause is rainfall:
early 2019 followed a failed north-east monsoon, and dry bare soil passes an NDBI / NDVI built-up threshold. Index
thresholds therefore measure greenness, not urban growth, from year to year.

Fix: the year-varying input is Impact Observatory / Esri 10 m Annual Land Use Land Cover V2 (`io-lulc-annual-v02`,
Microsoft Planetary Computer, anonymous access). It is a deep model run on Sentinel-2 per year, trained to label
classes (water, trees, flooded vegetation, crops, built area, bare ground, rangeland) independently of the season.
Years 2019-2023 (2017-2018 predate Sentinel-5P; 2024+ not published).

Per year: class fractions per Sentinel-5P cell (tiles read windowed, nearest-neighbour sampled every `step` pixels,
default 80 m; UTM-zone overlaps removed). Sentinel-5P NO2: yearly mean, made LOCAL per year (~104 km box mean removed:
COVID 2020-21, the year's meteorology and processor upgrades cancel). Per-cell OLS trend over the years.

Models (emission-dispersion network, version 18 recipe), trained on the multi-year mean -> multi-year mean log NO2,
out-of-fold over 44 km blocks; predicted NO2 of year y = f(land cover of year y):
  A  land-cover fractions only (7 channels)
  B  land-cover fractions + time-invariant Sentinel-2 features (66, version 14 table); only the land cover varies by year
plus LightGBM on the same inputs (with 16-104 km rings).
Checks: map skill of each design, NULL (each cell's yearly land-cover deviations swapped with another cell's),
model-free built-area trend, NO2 level alone, 95 % block-bootstrap intervals (44 km blocks), split-half ceiling,
within-cell year-to-year correlation, land-cover stability (built-area reversals), growth stratum, named sites.
Projection to the horizon: cells with a clear built-area trend (> 0.5 pp/yr, t > 2) continue it (design B, 5 members).

Speed: land-cover tiles read 4 at a time; 4 parallel CPU training processes (or one per GPU with AMP); every
intermediate saved as soon as it is made; cached per year (io_lulc_{year}.parquet) for reuse via --cache_dir.
Rules: no weather / ERA5 / gas history / coordinates / calendar in any model input.
"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import TN_BBOX, s5p_grid, cell_index, dilate, block_folds, r2, log, add_context, boxmean, CITIES
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within, Model
from landuse_v18 import build_nets
from landuse_v20 import s5p_year, logmean, chg_metrics

NEIGH = ["Karnataka", "Kerala", "Andhra Pradesh"]
SITES = {**CITIES, "Bengaluru": TOWNS["Bengaluru"]}
PC = "https://planetarycomputer.microsoft.com/api"
COLL = "io-lulc-annual-v02"
CLASSES = {1: "water", 2: "trees", 4: "flooded_veg", 5: "crops", 7: "built", 8: "bare", 11: "rangeland"}
RINGS = ("r1_", "r3_", "r5_", "r9_")


# ----------------------------------------------------------------------------- annual land cover
def _get(url, js=None, tries=6):
    import requests
    for k in range(tries):
        try:
            r = requests.post(url, json=js, timeout=60) if js is not None else requests.get(url, timeout=60)
            r.raise_for_status(); return r.json()
        except Exception:
            if k == tries - 1: raise
            time.sleep(3 * (k + 1))


def io_items(year):
    js = {"collections": [COLL], "bbox": list(TN_BBOX), "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 50}
    return [f for f in _get(f"{PC}/stac/v1/search", js)["features"] if f["properties"].get("start_datetime", "")[:4] == str(year)]


def io_tile_counts(item, tf5, H, W, step):
    """class pixel counts per Sentinel-5P cell for one UTM-zone tile (zone overlaps removed by lon 78 / lat 8 cut)."""
    import rasterio
    from rasterio.windows import from_bounds, Window
    from rasterio.warp import transform_bounds
    from rasterio.enums import Resampling
    from affine import Affine
    from pyproj import Transformer
    zone = item["id"][:3]
    lonlo, lonhi = (78.0, 1e9) if zone.startswith("44") else (-1e9, 78.0)
    latlo, lathi = (8.0, 1e9) if zone.endswith("P") else (-1e9, 8.0)
    href = item["assets"]["data"]["href"] + "?" + _get(f"{PC}/sas/v1/token/{COLL}")["token"]
    for k in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
                with rasterio.open(href) as s:
                    l, b, r, t = transform_bounds("EPSG:4326", s.crs, *TN_BBOX, densify_pts=21)
                    win = from_bounds(l, b, r, t, s.transform).intersection(Window(0, 0, s.width, s.height))
                    win = Window(int(win.col_off), int(win.row_off), int(win.width), int(win.height))
                    oh, ow = max(1, win.height // step), max(1, win.width // step)
                    x = s.read(1, window=win, out_shape=(oh, ow), resampling=Resampling.nearest)
                    wt = s.window_transform(win) * Affine.scale(win.width / ow, win.height / oh); crs = s.crs
            break
        except Exception:
            if k == 3: raise
            time.sleep(5 * (k + 1))
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    N = H * W; cnt = np.zeros(N * 12)
    for r0 in range(0, oh, 400):
        xr = x[r0:r0 + 400]; rr, cc = np.nonzero((xr > 0) & (xr != 9) & (xr != 10))
        if not len(rr): continue
        lo, la = tr.transform(wt.c + (cc + 0.5) * wt.a, wt.f + (rr + r0 + 0.5) * wt.e)
        cell, inn = cell_index(np.asarray(lo), np.asarray(la), tf5, H, W)
        keep = inn & (lo >= lonlo) & (lo < lonhi) & (la >= latlo) & (la < lathi)
        cnt += np.bincount(cell[keep] * 12 + xr[rr, cc][keep].astype(int), minlength=N * 12)
    return cnt.reshape(N, 12)


def io_years(years, tf5, H, W, a, out):
    """per-year class fractions (N x 7) + valid pixel count; cached as io_lulc_{year}.parquet."""
    res, todo = {}, []
    for y in years:
        hit = glob.glob(os.path.join(a.cache_dir, "**", f"io_lulc_{y}.parquet"), recursive=True) if a.cache_dir else []
        if hit: res[y] = pd.read_parquet(hit[0]); log(f"land cover {y}: reused {hit[0]}")
        else: todo.append(y)
    jobs = [(y, it) for y in todo for it in io_items(y)]
    log(f"land cover: reading {len(jobs)} tiles for years {todo}")
    acc = {y: np.zeros((H * W, 12)) for y in todo}
    with ThreadPoolExecutor(a.io_workers) as ex:
        futs = {ex.submit(io_tile_counts, it, tf5, H, W, a.step): (y, it["id"]) for y, it in jobs}
        for fu in futs:
            y, iid = futs[fu]; acc[y] += fu.result(); log(f"land cover tile {iid} done")
    for y in todo:
        c = acc[y]; tot = c[:, list(CLASSES)].sum(1)
        df = pd.DataFrame({f"lc_{nm}": c[:, k] / np.maximum(tot, 1) for k, nm in CLASSES.items()}); df["lc_npx"] = tot
        # fail fast: central Chennai must read as built-up and fractions must be sane, else the reader is wrong
        cx, cy = CITIES["Chennai"]; cc_ = int((cx - tf5.c) / tf5.a); rr_ = int((cy - tf5.f) / tf5.e)
        ch = df["lc_built"].values.reshape(H, W)[max(rr_ - 1, 0):rr_ + 2, max(cc_ - 1, 0):cc_ + 2]
        log(f"land cover {y}: cells with data {(tot > 0).sum()}, Chennai core built fraction {np.nanmax(ch):.2f}, "
            f"mean built {df['lc_built'][tot > 0].mean():.3f}")
        assert np.nanmax(ch) > 0.3 and (tot > 0).sum() > 3000, "land-cover reader sanity check failed"
        df.to_parquet(os.path.join(out, f"io_lulc_{y}.parquet")); res[y] = df          # checkpoint per year
    return res


def train_edn(X, ygrid, mask, seed, epochs, device):
    """Same recipe as landuse_v18.train_net('edn', ...) with one member, on `device` (AMP on CUDA)."""
    import torch
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    _, EDN = build_nets()
    H, W = X.shape[1:]
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    yc = float(np.nanmedian(ygrid[mask]))
    Xt = torch.tensor(X[None], device=device); Y = torch.tensor(np.nan_to_num(ygrid - yc), dtype=torch.float32, device=device)
    bid = (np.arange(H)[:, None] // 8) * 1000 + np.arange(W)[None, :] // 8
    ub = np.unique(bid[mask]); vb = rng.choice(ub, max(1, int(len(ub) * 0.12)), replace=False)
    val = mask & np.isin(bid, vb); fit = mask & ~dilate(val, 1)
    Mf = torch.tensor(fit, device=device); Mv = torch.tensor(val, device=device)
    net = EDN(X.shape[0]).to(device)
    with torch.no_grad():
        net.b.fill_(float(np.log(np.expm1(0.5)))); net.amp.fill_(float(np.log(np.expm1(0.12))))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); k = int(rng.integers(4)); fl = bool(rng.integers(2))
        xi, yi, mi = torch.rot90(Xt, k, (2, 3)), torch.rot90(Y, k, (0, 1)), torch.rot90(Mf, k, (0, 1))
        if fl: xi, yi, mi = torch.flip(xi, (3,)), torch.flip(yi, (1,)), torch.flip(mi, (1,))
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = net(xi)[0]
        loss = ((out.float() - yi) ** 2)[mi].mean()
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad(): vl = float(((net(Xt)[0] - Y) ** 2)[Mv].mean())
            if vl < best - 1e-5: best, bad, state = vl, 0, {k_: v.detach().clone() for k_, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 20: break
    net.load_state_dict(state); net.eval()
    return net, yc


def _job(args):
    X, ygrid, mask, seed, epochs, device, threads = args
    import torch
    torch.set_num_threads(threads)
    net, yc = train_edn(X, ygrid, mask, seed, epochs, device)
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}, yc


def train_many(jobs, a):
    """jobs: list of (X, ygrid, mask, seed). Parallel over CPU cores or over GPUs. Returns [(net_on_cpu, yc), ...]."""
    import torch, multiprocessing as mp
    ng = torch.cuda.device_count()
    devs, workers, threads = ([f"cuda:{i}" for i in range(ng)], ng, 1) if ng else (["cpu"], a.cpu_workers, max(1, 4 // a.cpu_workers))
    args = [(X, yg, m, sd, a.epochs, devs[i % len(devs)], threads) for i, (X, yg, m, sd) in enumerate(jobs)]
    if workers <= 1: out = [_job(x) for x in args]
    else:
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex: out = list(ex.map(_job, args))
        except Exception as e:                                               # never lose the hours of reading before this point
            log(f"parallel training failed ({e!r}); falling back to sequential")
            torch.set_num_threads(4); out = [_job((*x[:5], "cuda:0" if ng else "cpu", 4)) for x in args]
    _, EDN = build_nets(); nets = []
    for st_, yc in out:
        net = EDN(jobs[0][0].shape[0]); net.load_state_dict(st_); net.eval(); nets.append((net, yc))
    return nets


def predict(nets, X, device="cpu"):
    """mean over members; X: C x H x W or B x C x H x W -> (B x) H x W, plus members array."""
    import torch
    Xb = X[None] if X.ndim == 3 else X
    with torch.no_grad():
        t = torch.tensor(Xb, dtype=torch.float32, device=device)
        m = np.stack([(net(t) + yc).cpu().numpy() for net, yc in nets])
    return m


def slope(V, t):
    """V: years x N (NaN allowed only where the whole cell is excluded). OLS slope per cell."""
    tc = t - t.mean()
    return (tc[:, None] * (V - V.mean(0))).sum(0) / (tc ** 2).sum()




def main(a):
    import torch
    os.makedirs(a.out, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    t0 = time.time()
    log(f"years {a.years}; GPUs {torch.cuda.device_count()}; CPU training processes {a.cpu_workers}")
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    years = np.array(a.years); tt = years.astype(float)
    LCN = [f"lc_{nm}" for nm in CLASSES.values()]
    # ------------------------------------------------------------------ 1. annual land cover
    lc = io_years([int(y) for y in years], tf5, H, W, a, a.out)
    L = {y: lc[int(y)][LCN].values.astype(np.float64) for y in years}
    npx = {y: lc[int(y)]["lc_npx"].values for y in years}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in years]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in years])
    Lbar = np.mean([L[y] for y in years], 0)
    log(f"land cover read ({(time.time() - t0) / 60:.0f} min); cells with all years: {has_lc.sum()}; median sampled px/cell {full:.0f}")
    # ------------------------------------------------------------------ 2. NO2 per year
    st = {y: s5p_year(a.s5p_dir, int(y), H, W) for y in years}
    yl, nn = {}, {}
    for y in years: yl[y], nn[y] = logmean(st[y])
    valid = (s2cells & has_lc & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8)
             & np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in years]))
    ev = valid
    ybar = np.where(valid, np.mean([yl[y] for y in years], 0), np.nan)
    log(f"valid land cells {valid.sum()}; S5P windows per year " + str({int(y): len(st[y]) for y in years}))
    # land-cover checks: drift and stability (built area should rarely revert)
    chk = pd.DataFrame([{"year": int(y), "S5P_windows": len(st[y]), "state_median_NO2": float(np.exp(np.nanmedian(yl[y][ev]))),
                         **{f"mean_{c}": float(L[y][ev, k].mean()) for k, c in enumerate(LCN)}} for y in years])
    bi = LCN.index("lc_built")
    rev = pd.DataFrame([{"from": int(years[i]), "to": int(years[i + 1]),
                         "cells_built_up_gt1pp": float((L[years[i + 1]][ev, bi] - L[years[i]][ev, bi] > 0.01).mean()),
                         "cells_built_down_gt1pp": float((L[years[i + 1]][ev, bi] - L[years[i]][ev, bi] < -0.01).mean())}
                        for i in range(len(years) - 1)])
    chk.to_csv(f"{a.out}/landcover_yearly_checks.csv", index=False); rev.to_csv(f"{a.out}/landcover_built_stability.csv", index=False)
    print("\n=== Land cover per year (mean fractions over evaluated cells) ===\n" + chk.round(4).to_string(index=False))
    print("\n=== Built-area stability: share of cells gaining / losing > 1 pp between consecutive years ===\n" + rev.round(4).to_string(index=False))
    # ------------------------------------------------------------------ 3. inputs
    s2_all = design_sets(feat)["s2_all"]; s2_local = [c for c in s2_all if not c.startswith(RINGS)]
    S = feat[s2_local].values.astype(np.float64)
    has = s2cells
    def zs(X_, ref):
        mu = np.nanmean(ref[has], 0); sd = np.nanstd(ref[has], 0) + 1e-6
        return np.where(has[:, None], np.nan_to_num((X_ - mu) / sd), 0.0).astype(np.float32)
    ZS = zs(S, S); ZL = {y: zs(L[y], Lbar) for y in years}; ZLbar = zs(Lbar, Lbar)
    idx = np.where(ev)[0]; perm = np.random.default_rng(11).permutation(idx)
    ZLn = {}
    for y in years:
        z = ZLbar.copy(); z[idx] = ZLbar[idx] + (ZL[y] - ZLbar)[perm]; ZLn[y] = z
    cov = has.reshape(1, H, W).astype(np.float32)
    rast = lambda Z: Z.T.reshape(Z.shape[1], H, W)
    design = {"A_landcover": lambda zl: np.concatenate([rast(zl), cov], 0),
              "B_landcover+S2": lambda zl: np.concatenate([rast(zl), rast(ZS), cov], 0)}
    ctx = lambda X_, names: add_context(pd.DataFrame(X_, columns=names), H, W, s2cells.reshape(H, W)).values
    XS2 = feat[s2_all].values
    lgb_in = {"A_landcover": lambda Ly: ctx(Ly, LCN), "B_landcover+S2": lambda Ly: np.hstack([ctx(Ly, LCN), XS2])}
    # ------------------------------------------------------------------ 4. hindcast (out-of-fold, 44 km blocks)
    valid2d = valid.reshape(H, W); ygrid = ybar.reshape(H, W)
    fold = block_folds(valid2d, H, W, a.block, 5, 0)
    trm = {f: valid2d & ~dilate((fold == f) & valid2d, 2) for f in range(5)}
    P = {}                                                                   # P[(model, design, kind)][year] -> N array
    for dn, mk in design.items():
        Xbar = mk(ZLbar)
        nets = train_many([(Xbar, ygrid, trm[f], 1000 * len(dn) + 100 * f + e) for f in range(5) for e in range(a.n_ens)], a)
        for kind in ("bar", "year", "null"): P[("EDN", dn, kind)] = {y: np.full(N, np.nan) for y in years}
        for f in range(5):
            te = ((fold == f) & valid2d).reshape(-1); nf = nets[f * a.n_ens:(f + 1) * a.n_ens]
            pb = predict(nf, Xbar).mean(0)[0].reshape(-1)
            for y in years:
                P[("EDN", dn, "bar")][y][te] = pb[te]
                P[("EDN", dn, "year")][y][te] = predict(nf, mk(ZL[y])).mean(0)[0].reshape(-1)[te]
                P[("EDN", dn, "null")][y][te] = predict(nf, mk(ZLn[y])).mean(0)[0].reshape(-1)[te]
        Xlb = lgb_in[dn](Lbar); Xly = {y: lgb_in[dn](L[y]) for y in years}
        P[("LightGBM", dn, "bar")] = {y: np.full(N, np.nan) for y in years}; P[("LightGBM", dn, "year")] = {y: np.full(N, np.nan) for y in years}
        for f in range(5):
            te = ((fold == f) & valid2d).reshape(-1); tr = trm[f].reshape(-1)
            m = Model("lgbm_all").fit(Xlb[tr], ybar[tr]); pb = m.predict(Xlb[te])
            for y in years:
                P[("LightGBM", dn, "bar")][y][te] = pb; P[("LightGBM", dn, "year")][y][te] = m.predict(Xly[y][te])
        log(f"design {dn} done ({(time.time() - t0) / 60:.0f} min)")
    lvl = pd.DataFrame([dict(model=m_, design=d_, map_R2_oof=r2(ybar[valid], P[(m_, d_, "bar")][years[0]][valid]))
                        for (m_, d_, k_) in P if k_ == "bar"])
    lvl = pd.concat([lvl, pd.DataFrame([dict(model="reference: v18 LightGBM / EDN on Sentinel-2 only", design="(44 km)", map_R2_oof=np.nan)])])
    lvl.to_csv(f"{a.out}/map_skill.csv", index=False)
    print("\n=== Map skill (out-of-fold R2, multi-year mean log NO2; v18 reference: LightGBM 0.728, EDN 0.662) ===\n" + lvl.round(3).to_string(index=False))
    # ------------------------------------------------------------------ 5. trend comparison
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LO = np.stack([loc(yl[y]) for y in years]); obs = slope(LO, tt)
    tslope = lambda D: slope(np.stack([loc(D[y]) for y in years]), tt)
    bsl = slope(np.stack([L[y][:, bi] for y in years]), tt)
    ev2 = ev.reshape(H, W).astype(float)
    b16 = boxmean(np.where(ev, bsl, 0).reshape(H, W), ev2, 1).reshape(-1)
    preds = {}
    for dn in design:
        preds[f"EDN {dn}"] = tslope(P[("EDN", dn, "year")])
        preds[f"NULL: EDN {dn}, yearly land-cover changes swapped between cells"] = tslope(P[("EDN", dn, "null")])
        preds[f"LightGBM {dn}"] = tslope(P[("LightGBM", dn, "year")])
    preds["model-free: built-area trend in cell"] = loc(bsl); preds["model-free: built-area trend within 16 km"] = loc(b16)
    preds["NO2 level alone (processor-bias check)"] = loc(ybar)
    half = []
    for par in (0, 1): half.append(slope(np.stack([loc(logmean(st[y][par::2])[0]) for y in years]), tt))
    okh = ev & np.isfinite(half[0]) & np.isfinite(half[1])
    rh = float(np.corrcoef(half[0][okh], half[1][okh])[0, 1]); rel = 2 * rh / (1 + rh); ceiling = float(np.sqrt(max(rel, 0)))
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block
    rngb = np.random.default_rng(5)
    def boot(o, p, b, reps=1000):
        grp = [np.where(b == u)[0] for u in np.unique(b)]; out = []
        for _ in range(reps):
            ii = np.concatenate([grp[k] for k in rngb.integers(0, len(grp), len(grp))])
            if np.std(p[ii]) > 0: out.append(np.corrcoef(o[ii], p[ii])[0, 1])
        return np.percentile(out, [2.5, 97.5])
    hind = []
    for scope, sm in {"all evaluated cells": ev, "Tamil Nadu": ev & (reg == "Tamil Nadu"), "Karnataka+Kerala+Andhra": ev & np.isin(reg, NEIGH)}.items():
        sm = sm & np.isfinite(obs)
        for name, p in preds.items():
            mm = sm & np.isfinite(p); lo_, hi_ = boot(obs[mm], p[mm], bid[mm])
            hind.append(dict(scope=scope, predictor=name, **chg_metrics(obs[mm], p[mm], ybar[mm], not name.startswith(("model-free", "NO2 level"))),
                             r_CI95_lo=lo_, r_CI95_hi=hi_))
    hind = pd.DataFrame(hind)
    within = {}
    for dn in design:
        Pd = np.stack([loc(P[("EDN", dn, "year")][y]) for y in years])
        within[dn] = float(np.corrcoef((LO - LO.mean(0))[:, ev].ravel(), (Pd - Pd.mean(0))[:, ev].ravel())[0, 1])
    best = "EDN B_landcover+S2"; pe = preds[best]
    q = np.nanquantile(bsl[ev], 0.95); top = ev & (bsl >= q); rest = ev & (bsl < q)
    se = lambda v: float(np.nanstd(v) / np.sqrt(np.isfinite(v).sum()))
    strat = pd.DataFrame([dict(group=g, n=int(m.sum()), built_pp_per_yr=float(np.nanmean(bsl[m]) * 100), obs_local_NO2_pct_per_yr=float(np.nanmean(obs[m]) * 100),
                               obs_se=se(obs[m]) * 100, pred_pct_per_yr=float(np.nanmean(pe[m]) * 100))
                          for g, m in ((f"top 5 % built-area trend (>= {q * 100:.2f} pp/yr)", top), ("other 95 %", rest))])
    areas = []
    for nm, (cx, cy) in SITES.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111)
        for zone, zm in (("core <10 km", d < 10), ("fringe 10-30 km", (d >= 10) & (d < 30))):
            m = ev & zm
            if m.sum() >= 3:
                areas.append(dict(site=nm, zone=zone, n=int(m.sum()), built_frac_mean=float(Lbar[m, bi].mean()), built_pp_per_yr=float(bsl[m].mean() * 100),
                                  obs_local_NO2_pct_per_yr=float(np.nanmean(obs[m]) * 100), pred_pct_per_yr=float(np.nanmean(pe[m]) * 100)))
    areas = pd.DataFrame(areas)
    # ------------------------------------------------------------------ 6. projection (design B, all cells, members)
    tc = tt - tt.mean(); LS = np.stack([L[y] for y in years])
    Lsl = (tc[:, None, None] * (LS - LS.mean(0))).sum(0) / (tc ** 2).sum()
    res_ = LS - (LS.mean(0) + tc[:, None, None] * Lsl)
    bse = np.sqrt((res_[:, :, bi] ** 2).sum(0) / max(len(years) - 2, 1) / (tc ** 2).sum())
    grow = ev & (Lsl[:, bi] > a.grow_thr) & (Lsl[:, bi] / np.maximum(bse, 1e-9) > 2)
    def at(year_):
        X_ = np.clip(LS.mean(0) + (year_ - tt.mean()) * Lsl, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    Lnow, Lh = at(years[-1]), np.where(grow[:, None], at(a.horizon), at(years[-1]))
    mk = design["B_landcover+S2"]
    nets = train_many([(mk(ZLbar), ygrid, valid2d, 7000 + e) for e in range(a.n_members)], a)
    pn = predict(nets, mk(zs(Lnow, Lbar)))[:, 0]; ph = predict(nets, mk(zs(Lh, Lbar)))[:, 0]
    pc = 100 * (np.exp(ph - pn) - 1); pcm = pc.mean(0).reshape(-1); pcsd = pc.std(0).reshape(-1)
    proj = pd.DataFrame([dict(region=g, cells=int(gm.sum()), growth_cells=int((gm & grow).sum()), mean_pct_all=float(pcm[gm].mean()),
                              mean_pct_growth=float(pcm[gm & grow].mean()) if (gm & grow).any() else np.nan, p95_pct=float(np.percentile(pcm[gm], 95)))
                         for g, gm in {"Tamil Nadu": valid & (reg == "Tamil Nadu"), **{r_: valid & (reg == r_) for r_ in NEIGH}}.items() if gm.any()])
    sites = []
    for nm, (cx, cy) in {**SITES, **{t: v for t, v in TOWNS.items() if t not in SITES}}.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111); m = valid & (d < 15)
        if m.sum(): sites.append(dict(site=nm, cells=int(m.sum()), growth_cells=int((m & grow).sum()), built_pp_per_yr=float(Lsl[m, bi].mean() * 100),
                                      pct_to_horizon=float(pcm[m].mean()), member_sd=float(pcsd[m].mean())))
    sites = pd.DataFrame(sites).sort_values("pct_to_horizon", ascending=False)
    topc = np.argsort(-np.where(valid, pcm, -1e9))[:15]
    top15 = pd.DataFrame({"lon": lon[topc].round(3), "lat": lat[topc].round(3), "region": reg[topc],
                          "built_pp_per_yr": (Lsl[topc, bi] * 100).round(2), "pct_to_horizon": pcm[topc].round(2)})
    # ------------------------------------------------------------------ outputs
    hind.to_csv(f"{a.out}/trend_hindcast.csv", index=False); strat.to_csv(f"{a.out}/trend_growth_stratum.csv", index=False)
    areas.to_csv(f"{a.out}/trend_sites.csv", index=False); proj.to_csv(f"{a.out}/projection_regions.csv", index=False)
    sites.to_csv(f"{a.out}/projection_sites.csv", index=False); top15.to_csv(f"{a.out}/projection_top_cells.csv", index=False)
    np.save(f"{a.out}/projection_pct_grid.npy", pcm.reshape(H, W))
    pd.DataFrame({"cell": idx, "region": reg[ev], "lon": lon[ev], "lat": lat[ev], "ybar": ybar[ev], "obs_trend": obs[ev], "built_trend": bsl[ev],
                  "pred_trend": pe[ev], "growth_cell": grow[ev], "pct_to_horizon": pcm[ev],
                  **{f"obs_local_{int(y)}": LO[i][ev] for i, y in enumerate(years)}}).to_parquet(f"{a.out}/trend_cells.parquet")
    json.dump({"args": vars(a), "split_half_r": rh, "trend_reliability": rel, "max_achievable_r": ceiling, "within_cell_r": within,
               "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print(f"\n=== Trend {years[0]}-{years[-1]}: local NO2 trend per cell, observed vs predicted (out-of-fold, {a.block * 5.5:.0f} km blocks) ===")
    print(f"split-half reliability of the observed trend r = {rh:.3f} -> highest correlation any predictor can reach ~ {ceiling:.2f}")
    print(hind.round(3).to_string(index=False))
    print("\nwithin-cell year-to-year correlation (local anomaly, EDN vs observed): " + str({k: round(v, 3) for k, v in within.items()}))
    print("\n=== Growth stratum ===\n" + strat.round(3).to_string(index=False))
    print("\n=== Sites ===\n" + areas.round(3).to_string(index=False))
    print(f"\n=== Projection to {a.horizon}: cells with a clear built-area trend continue it; CONDITIONAL on the trend test above ===")
    print(proj.round(2).to_string(index=False)); print(sites.round(2).to_string(index=False)); print(top15.to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v21")
    ap.add_argument("--years", type=lambda s: [int(x) for x in s.split(",")], default=[2019, 2020, 2021, 2022, 2023])
    ap.add_argument("--horizon", type=int, default=2030)
    ap.add_argument("--step", type=int, default=8, help="sample every step-th 10 m land-cover pixel (8 = 80 m)")
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--cache_dir", default="")
    ap.add_argument("--min_obs", type=int, default=15); ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=500); ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--n_members", type=int, default=5)
    ap.add_argument("--cpu_workers", type=int, default=4, help="parallel training processes on a CPU session (4 cores)")
    ap.add_argument("--grow_thr", type=float, default=0.005, help="built-area fraction gain per year (0.005 = 0.5 pp/yr)")
    main(ap.parse_args())
