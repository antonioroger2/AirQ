#!/usr/bin/env python3
"""landuse_v22.py - Kaggle version 22: a direct LONGITUDINAL land-use model of the local NO2 trend.

Version 21 (annual land cover 2019-2023, Impact Observatory / Esri io-lulc-annual-v02) found a real observational
signal: cells whose built area grew fastest show a rising LOCAL NO2 trend (top 5 %: +0.41 %/yr, SE 0.08, vs -0.02 %/yr),
and the built-area trend within 16 km correlates with the local NO2 trend (r 0.15, 95 % CI 0.08-0.23; neighbours 0.25).
But the version 21 networks were trained on the multi-year MEAN map (space-for-time) and carried only part of this
signal to the trend (EDN A r 0.09; with Sentinel-2 added, ~0): a level model is dominated by static features.

Version 22 learns the trend directly. Target: each cell's local NO2 trend (per-year local anomaly: ~104 km box mean
removed, so COVID, weather of the year and processor changes cancel; OLS slope over the years). Inputs: land cover only
- per class, the 2019-2023 trend and the mean fraction, in the cell and in 16-104 km rings - optionally plus the
time-invariant Sentinel-2 features as modifiers. No NO2 history, weather, coordinates or calendar in any input.

Evaluation (all out-of-fold, 44 km spatial blocks, 2-cell buffer, 3 block-grid offsets):
  M1 ridge on built-area trend in the cell + rings (5 inputs, interpretable)
  M2 ridge on all class trends + rings
  M3 LightGBM on class trends + class means (+ rings)            <- main model
  M4 M3 + time-invariant Sentinel-2 features
  NULL: M3 refitted with each cell's land-cover trends swapped with another cell's (rings recomputed)
  model-free built-area trend within 16 km; NO2 level alone (processor-bias check)
  Transfer: train Tamil Nadu only -> test Karnataka / Kerala / Andhra (20 km gap).
Robustness: NO2 trend over 2019-2025 (more NO2 years, land-cover trend 2019-2023) and 2019-2022 (drops the 2023
land-cover map, which shows a step in built area). Dose-response by decile, effect size (% NO2 per pp built area)
with 44 km block-bootstrap intervals; split-half ceiling. Projection to the horizon = predicted local trend continued.
Speed: CPU only (small tables); LightGBM uses 4 cores; seeds x models in 4 parallel processes.
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log, add_context, boxmean
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within, Model
from landuse_v20 import s5p_year, logmean, chg_metrics
from landuse_v21 import CLASSES, NEIGH, SITES, io_years, slope

LCN = [f"lc_{nm}" for nm in CLASSES.values()]
BI = LCN.index("lc_built")
RADII = (1, 3, 5, 9)


def ring(df, H, W, valid):
    return add_context(df, H, W, valid, RADII)


def fit_predict(job):
    kind, Xtr, ytr, Xte, seed = job
    import os; os.environ["OMP_NUM_THREADS"] = "1"
    if kind == "ridge":
        m = Model("ridge").fit(Xtr, ytr)
    else:
        import lightgbm as lgb
        Xtr_ = np.nan_to_num(Xtr); Xte = np.nan_to_num(Xte)
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=60, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, random_state=seed, n_jobs=1,
                              verbose=-1).fit(Xtr_, ytr)
    return m.predict(Xte)


def main(a):
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    lcy = list(range(2019, 2024))
    lc = io_years(lcy, tf5, H, W, a, a.out)                                   # cached tables from version 21
    L = {y: lc[y][LCN].values.astype(float) for y in lcy}; npx = {y: lc[y]["lc_npx"].values for y in lcy}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in lcy]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in lcy])
    no2y = list(range(2019, 2026)); st = {y: s5p_year(a.s5p_dir, y, H, W) for y in no2y}
    yl, nn = {}, {}
    for y in no2y: yl[y], nn[y] = logmean(st[y])
    ok_no2 = lambda ys: np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in ys])
    ev = s2cells & has_lc & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8) & ok_no2(no2y)
    ev2 = ev.reshape(H, W); idx = np.where(ev)[0]
    log(f"evaluated cells {ev.sum()} (all NO2 years 2019-2025 + land cover 2019-2023); S5P windows " + str({y: len(st[y]) for y in no2y}))
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LOC = {y: loc(yl[y]) for y in no2y}
    ybar = np.mean([yl[y] for y in lcy], 0)
    def no2_trend(ys, sub=None):
        V = np.stack([loc(logmean(st[y] if sub is None else st[y][sub::2])[0]) if sub is not None else LOC[y] for y in ys])
        return slope(V, np.array(ys, float))
    targets = {"NO2 2019-2023": (lcy, lcy), "NO2 2019-2025 (land cover 2019-2023)": (no2y, lcy), "NO2 2019-2022 (land cover 2019-2022)": (lcy[:-1], lcy[:-1])}
    S2 = feat[[c for c in design_sets(feat)["s2_all"]]].values
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block
    rngb = np.random.default_rng(5)
    def boot(f, *arrs, reps=1000):
        b = bid[ev]; grp = [np.where(b == u)[0] for u in np.unique(b)]; out = []
        for _ in range(reps):
            ii = np.concatenate([grp[k] for k in rngb.integers(0, len(grp), len(grp))])
            v = f(*[x[ii] for x in arrs])
            if np.isfinite(v): out.append(v)
        return np.percentile(out, [2.5, 97.5])
    corr = lambda o, p: np.corrcoef(o, p)[0, 1] if np.std(p) > 0 else np.nan
    ols = lambda o, p: np.polyfit(p, o, 1)[0]

    allres, dose, eff, tr_rows = [], [], [], []
    keep = {}
    for tname, (ys_no2, ys_lc) in targets.items():
        obs = no2_trend(ys_no2)[ev]
        t = np.array(ys_lc, float); LS = np.stack([L[y] for y in ys_lc])
        Lsl = (((t - t.mean())[:, None, None] * (LS - LS.mean(0))).sum(0) / ((t - t.mean()) ** 2).sum())
        Lbar = LS.mean(0)
        TR = pd.DataFrame(Lsl * 100, columns=[f"trend_{c}" for c in LCN])   # pp / yr
        MB = pd.DataFrame(Lbar, columns=[f"mean_{c}" for c in LCN])
        TRr = ring(TR, H, W, ev2); MBr = ring(MB, H, W, ev2)
        perm = np.random.default_rng(11).permutation(idx); TRn = TR.copy(); TRn.iloc[idx] = TR.iloc[perm].values
        TRnr = ring(TRn, H, W, ev2)
        bcols = [c for c in TRr.columns if c.endswith("trend_lc_built")]
        X = {"M1 ridge: built-area trend, cell + rings": ("ridge", TRr[bcols].values),
             "M2 ridge: all class trends, cell + rings": ("ridge", TRr.values),
             "M3 LightGBM: class trends + class means, cell + rings": ("lgbm", np.hstack([TRr.values, MBr.values])),
             "M4 LightGBM: M3 + time-invariant Sentinel-2": ("lgbm", np.hstack([TRr.values, MBr.values, S2])),
             "NULL: M3 with land-cover trends swapped between cells": ("lgbm", np.hstack([TRnr.values, MBr.values]))}
        if tname != "NO2 2019-2023":
            X = {k: v for k, v in X.items() if k.startswith(("M1", "M3", "NULL"))}
        # out-of-fold predictions, 3 block-grid offsets, all jobs in parallel
        ytr_all = no2_trend(ys_no2); jobs, meta = [], []
        for sd in range(a.seeds):
            fold = block_folds(ev2, H, W, a.block, 5, sd).reshape(-1)
            for f in range(5):
                te = ev & (fold == f); tr = ev & ~dilate((fold == f).reshape(H, W) & ev2, 2).reshape(-1)
                ytr = ytr_all[tr]
                for name, (kind, Xm) in X.items():
                    jobs.append((kind, Xm[tr], ytr, Xm[te], sd)); meta.append((name, sd, te))
        with ProcessPoolExecutor(a.workers) as ex: outs = list(ex.map(fit_predict, jobs))
        P = {name: np.zeros((a.seeds, N)) for name in X}
        for (name, sd, te), o in zip(meta, outs): P[name][sd, te] = o
        preds = {name: P[name].mean(0)[ev] for name in X}
        b16 = boxmean(np.where(ev, Lsl[:, BI], 0).reshape(H, W), ev2.astype(float), 1).reshape(-1)
        preds["model-free: built-area trend within 16 km"] = loc(b16)[ev]
        preds["NO2 level alone (processor-bias check)"] = loc(ybar)[ev]
        log(f"{tname}: {len(jobs)} fits done ({(time.time() - t0) / 60:.1f} min)")
        # split-half ceiling
        half = [no2_trend(ys_no2, sub=p)[ev] for p in (0, 1)]; ok = np.isfinite(half[0]) & np.isfinite(half[1])
        rh = np.corrcoef(half[0][ok], half[1][ok])[0, 1]; ceil = float(np.sqrt(max(2 * rh / (1 + rh), 0)))
        rg = reg[ev]
        for scope, sm in {"all": np.ones(len(idx), bool), "Tamil Nadu": rg == "Tamil Nadu", "Karnataka+Kerala+Andhra": np.isin(rg, NEIGH)}.items():
            for name, p in preds.items():
                m = sm & np.isfinite(p) & np.isfinite(obs)
                lo_, hi_ = boot(lambda o, q, s: corr(o[s], q[s]), np.where(m, obs, 0), np.where(m, p, 0), m)
                allres.append(dict(target=tname, scope=scope, predictor=name, ceiling=ceil,
                                   **chg_metrics(obs[m], p[m], ybar[ev][m], name.startswith(("M", "NULL"))), r_CI95_lo=lo_, r_CI95_hi=hi_))
        # dose-response and effect size (model-free, built-area trend within 16 km)
        x16 = loc(b16)[ev] * 100; o = obs * 100
        q = np.nanquantile(x16, np.linspace(0, 1, 11))
        for k in range(10):
            m = (x16 >= q[k]) & (x16 <= q[k + 1])
            dose.append(dict(target=tname, decile=k + 1, built16_pp_per_yr=float(np.mean(x16[m])), n=int(m.sum()),
                             obs_local_NO2_pct_per_yr=float(np.mean(o[m])), se=float(np.std(o[m]) / np.sqrt(m.sum()))))
        s_ = ols(o, x16); ci = boot(lambda oo, xx: ols(oo, xx), o, x16)
        eff.append(dict(target=tname, effect_pct_NO2_per_yr_per_pp_built16_per_yr=s_, CI95_lo=ci[0], CI95_hi=ci[1], split_half_ceiling=ceil))
        keep[tname] = dict(obs=obs, preds=preds, X=X, Lsl=Lsl)
        # transfer: Tamil Nadu -> neighbours, 20 km gap
        tn = reg == "Tamil Nadu"; nb = np.isin(reg, NEIGH)
        trm = ev & tn & ~dilate((nb & ev).reshape(H, W), 4).reshape(-1)
        tem = ev & nb & ~dilate((tn & ev).reshape(H, W), 4).reshape(-1)
        for name, (kind, Xm) in X.items():
            if name.startswith(("M1", "M3", "NULL")):
                p = np.mean([fit_predict((kind, Xm[trm], ytr_all[trm], Xm[tem], s)) for s in range(a.seeds)], 0)
                tr_rows.append(dict(target=tname, predictor=name, n_train=int(trm.sum()), n_test=int(tem.sum()),
                                    **chg_metrics(ytr_all[tem], p, ybar[tem], True)))
    res = pd.DataFrame(allres); dose = pd.DataFrame(dose); eff = pd.DataFrame(eff); trn = pd.DataFrame(tr_rows)
    # ---------------------------------------------------------------- projection: main model, all cells, local trend continued
    k0 = "NO2 2019-2023"; name = "M3 LightGBM: class trends + class means, cell + rings"
    kind, Xm = keep[k0]["X"][name]; ytr = np.full(N, np.nan); ytr[ev] = keep[k0]["obs"]
    pt = np.mean([fit_predict((kind, Xm[ev], ytr[ev], Xm[ev], s)) for s in range(a.seeds)], 0)
    yrs = a.horizon - 2023; pct = np.full(N, np.nan); pct[ev] = 100 * (np.exp(pt * yrs) - 1)
    proj = pd.DataFrame([dict(region=g, cells=int(m.sum()), mean_pct=float(np.nanmean(pct[m])), p95_pct=float(np.nanpercentile(pct[m], 95)),
                              share_up=float(np.nanmean(pct[m] > 0))) for g, m in
                         {"Tamil Nadu": ev & (reg == "Tamil Nadu"), **{r_: ev & (reg == r_) for r_ in NEIGH}}.items() if m.any()])
    sites = []
    for nm, (cx, cy) in {**SITES, **{t_: v for t_, v in TOWNS.items() if t_ not in SITES}}.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111); m = ev & (d < 15)
        if m.sum(): sites.append(dict(site=nm, cells=int(m.sum()), built_pp_per_yr=float(keep[k0]["Lsl"][m, BI].mean() * 100),
                                      pct_local_to_horizon=float(np.nanmean(pct[m]))))
    sites = pd.DataFrame(sites).sort_values("pct_local_to_horizon", ascending=False)
    # ---------------------------------------------------------------- outputs
    res.to_csv(f"{a.out}/trend_model_oof.csv", index=False); dose.to_csv(f"{a.out}/dose_response.csv", index=False)
    eff.to_csv(f"{a.out}/effect_size.csv", index=False); trn.to_csv(f"{a.out}/transfer_TN_to_neighbours.csv", index=False)
    proj.to_csv(f"{a.out}/projection_regions.csv", index=False); sites.to_csv(f"{a.out}/projection_sites.csv", index=False)
    np.save(f"{a.out}/projection_local_pct_grid.npy", pct.reshape(H, W))
    pd.DataFrame({"cell": idx, "region": reg[ev], "lon": lon[ev], "lat": lat[ev], "obs_trend": keep[k0]["obs"],
                  **{f"pred_{k[:2]}": v for k, v in keep[k0]["preds"].items() if k.startswith("M")}, "pct_to_horizon": pct[ev]}).to_parquet(f"{a.out}/cells.parquet")
    json.dump({"args": vars(a), "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    show = ["target", "scope", "predictor", "n", "pearson", "spearman", "partial_r_given_level", "R2", "r_CI95_lo", "r_CI95_hi", "ceiling"]
    print("\n=== Local NO2 trend: observed vs predicted, out-of-fold (44 km blocks, mean of 3 block grids) ===")
    print(res[[c for c in show if c in res.columns]].round(3).to_string(index=False))
    print("\n=== Transfer: trained on Tamil Nadu only, tested on Karnataka + Kerala + Andhra (20 km gap) ===")
    print(trn[[c for c in ["target", "predictor", "n_train", "n_test", "pearson", "spearman", "partial_r_given_level", "R2"] if c in trn.columns]].round(3).to_string(index=False))
    print("\n=== Effect size (model-free): local NO2 trend per unit built-area trend within 16 km, 95 % block-bootstrap CI ===")
    print(eff.round(3).to_string(index=False))
    print("\n=== Dose-response by decile of built-area trend within 16 km ===\n" + dose.round(3).to_string(index=False))
    print(f"\n=== Projection to {a.horizon}: local NO2 change if each cell's 2019-2023 land-cover trend continues (M3) ===")
    print(proj.round(2).to_string(index=False)); print(sites.round(2).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v22"); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--horizon", type=int, default=2030); ap.add_argument("--min_obs", type=int, default=15)
    ap.add_argument("--block", type=int, default=8); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--io_workers", type=int, default=4)
    ap.add_argument("--step", type=int, default=8)
    main(ap.parse_args())
