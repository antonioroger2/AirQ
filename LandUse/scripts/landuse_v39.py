#!/usr/bin/env python3
"""landuse_v39.py - Kaggle version 39 (CPU): more forward tests and a 3-year horizon.
v38's clearest result (land-use term improves the 2-year forecast, more so at 15-25 km) rests on ONE test origin.
Adds io-lulc 2017 and 2018 (Planetary Computer) so origins start in 2020 (land-cover rate from >= 4 years) and:
  h=2 tests: origin 2022 (-> 2023-24, trained on 2020) and 2023 (-> 2024-25, trained on 2020-21)
  (a 3-year forward test is impossible: NO2 starts in 2019) and h=1 tests as before.
Everything else as v38 (conflict growth excluded, scales 1/3/5 cells).

landuse_v38.py - Kaggle version 38 (CPU): v37 forecast with (1) land-use growth zeroed in io-lulc/WorldCover
conflict cells (unconfirmed growth, e.g. Western Ghats, which v37's land-use map showed as false growth), and
(2) skill also scored after averaging target and forecasts over 3x3 and 5x5 cells (~15 and ~25 km), where
year-to-year noise averages out and a slow land-use signal should weigh more.

landuse_v37.py - Kaggle version 37 (CPU): a real NO2 FORECAST with an explicit, identified land-use growth term.

Why: a nowcast is redundant (Sentinel-5P is available); the goal is to forecast where local NO2 will change. v34 showed
that the dominant predictable part of the next two years is mean reversion of the NO2 field itself, so a forecast must
use the current NO2 state. The risk is that a flexible model then gives land use zero weight. Design to prevent that
without faking it:

  forecast(cell, origin t, horizon h) = g(W) + beta * U
    U    = local built-up growth within 16 km over the horizon, extrapolated from the cell's past rate (pp), known at t
    W    = everything else known at t: local NO2 history (last years, deviation from own mean, past trend, level,
           regional background), land-cover levels, other class rates, own-cell built rate, thermal-plant exposure
    beta = estimated by double machine learning (Robinson partialling, block cross-fitted LightGBM nuisances): the land-
           use effect net of NO2 history, plants and space-for-time levels. Not penalised away, not forced either: it
           is the data's estimate with a block-bootstrap CI.
    g    = LightGBM on W fitted to target - beta*U.
No weather, no reanalysis, no coordinates or calendar.

Target: local log NO2 (box-mean removed, 104 km) change, mean(t+1..t+h) - mean(t-1, t), h = 1 and 2 years.
Origins with land-cover history >= 3 years: t >= 2021. NO2 2019-2025; land cover 2019-2023, extrapolated linearly after.
Tests (strictly forward: training targets end no later than the test origin):
  test origin 2022 and 2023 (h=1: targets 2023, 2024; h=2: 2023-24, 2024-25), plus h=1 origin 2024 (target 2025)
  "time": all cells; "time+space": also 44 km spatial blocks held out (5 folds, 2-cell buffer)
Models: no change; past-trend persistence; LGBM history only; LGBM W (history + plants + land-cover levels, no growth);
        HYBRID g(W) + beta*U (land-use growth explicit); NULL hybrid (U permuted among cells); full LGBM (W + U free).
Land-use contribution = paired block-bootstrap gap HYBRID - W model, and beta itself (with region split).
Product: 2026-27 forecast map from origin 2025, trend and fast-growth (2x built rate) scenarios.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log, boxmean
from landuse_v16 import regions_within
from landuse_v20 import s5p_year, logmean
from landuse_v21 import CLASSES, NEIGH, SITES, io_years, slope
from landuse_v25 import thermal_plants

LCN = [f"lc_{nm}" for nm in CLASSES.values()]; BI = LCN.index("lc_built")
LGB = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def lgbm(X, y, seed=0, mono=None):
    import lightgbm as lgb
    p = dict(LGB, random_state=seed, n_jobs=os.cpu_count() or 4)
    if mono is not None: p["monotone_constraints"] = mono
    return lgb.LGBMRegressor(**p).fit(X, y)


def main(a):
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    lcy = list(range(2017, 2024)); lc = io_years(lcy, tf5, H, W, a, a.out)
    L = {y: lc[y][LCN].values.astype(float) for y in lcy}; npx = {y: lc[y]["lc_npx"].values for y in lcy}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in lcy]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in lcy])
    ny = list(range(2019, 2026)); yl = {}
    for y in ny:
        m_, n_ = logmean(s5p_year(a.s5p_dir, y, H, W)); yl[y] = np.where(n_ >= a.min_obs, m_, np.nan)
    fw = feat["s0_frac_water"].values; wfrac = np.where(np.isfinite(fw), fw, np.mean([L[y][:, LCN.index("lc_water")] for y in lcy], 0))
    ev = ((s2cells | has_lc) & has_lc & (reg != "sea/other") & (wfrac < 0.8) & np.logical_and.reduce([np.isfinite(yl[y]) for y in ny]))
    ev2 = ev.reshape(H, W); log(f"evaluated cells {ev.sum()} (NO2 valid every year 2019-2025)")
    lcc = np.zeros(N, bool)
    if a.lc_conflict: lcc[np.load(a.lc_conflict)] = True
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LO = {y: loc(yl[y]) for y in ny}
    RB = {y: boxmean(np.where(ev, yl[y], 0).reshape(H, W), ev2.astype(float), 9).reshape(-1) for y in ny}   # regional background
    b16 = lambda v: boxmean(np.where(ev, v, 0).reshape(H, W), ev2.astype(float), 1).reshape(-1)
    # land cover: observed 2019-2023, linear extrapolation after (as known at the origin)
    LS = np.stack([L[y] for y in lcy]); tl = np.array(lcy, float)
    def lc_slope(t):
        ys = [y for y in lcy if y <= t]; T = np.array(ys, float); tc = T - T.mean(); V = np.stack([L[y] for y in ys])
        return (tc[:, None, None] * (V - V.mean(0))).sum(0) / (tc ** 2).sum()
    SL23 = lc_slope(2023)
    def lc_at(y):
        if y <= 2023: return L[y]
        X_ = np.clip(LS.mean(0) + (y - tl.mean()) * SL23, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    # thermal plants (static: the database has no additions 2019-2023)
    pl = thermal_plants(a.plants); big = pl[pl.capacity_mw >= 500]
    D = np.hypot((lon[:, None] - pl.longitude.values[None]) * 108, (lat[:, None] - pl.latitude.values[None]) * 111)
    Dk = np.hypot((lon[:, None] - big.longitude.values[None]) * 108, (lat[:, None] - big.latitude.values[None]) * 111)
    PS = np.column_stack([np.log1p((pl.capacity_mw.values[None] * np.exp(-D / s_)).sum(1)) for s_ in (10, 25, 50)] + [np.log1p(Dk.min(1))])
    plantz = (Dk < a.plant_km).any(1)
    PSN = ["plant_exp10", "plant_exp25", "plant_exp50", "log_km_big_plant"]

    def design(t, h, built_mult=1.0):
        """rows for every evaluated cell at origin t; target NaN where t+h > 2025."""
        hy = [y for y in ny if y <= t]
        Hs = np.stack([LO[y] for y in hy]); mu = Hs.mean(0)
        f = {"lo_t": LO[t], "lo_tm1": LO[t - 1], "dev_recent": 0.5 * (LO[t] + LO[t - 1]) - mu, "trend_past": slope(Hs, np.array(hy, float)),
             "sd_past": Hs.std(0), "level_t": yl[t], "level_mean": np.mean([yl[y] for y in hy], 0), "background_t": RB[t],
             "background_chg": RB[t] - RB[hy[0]]}
        Lt = lc_at(t); sl = lc_slope(min(t, 2023))
        for k, nm in enumerate(LCN):
            f[nm] = Lt[:, k]; f[nm + "_rate"] = sl[:, k] * (built_mult if k == BI else 1.0)
        f["built16"] = b16(Lt[:, BI])
        for k, nm in enumerate(PSN): f[nm] = PS[:, k]
        slb = np.where(lcc, 0.0, sl[:, BI]) if a.exclude_growth else sl[:, BI]      # unconfirmed growth contributes nothing
        U = loc(b16(slb * built_mult)) * 100 * (h / 2 + 1)               # local built growth within 16 km over the horizon (pp)
        tgt = (np.mean([LO[y] for y in range(t + 1, t + h + 1)], 0) - 0.5 * (LO[t] + LO[t - 1])) if t + h <= 2025 else np.full(N, np.nan)
        df = pd.DataFrame(f).iloc[np.where(ev)[0]]
        df["U"] = U[ev]; df["y"] = 100 * tgt[ev]; df["cell"] = np.where(ev)[0]; df["t"] = t; df["h"] = h
        df["persist"] = 100 * f["trend_past"][ev] * (h / 2 + 1)
        return df

    HIST = ["lo_t", "lo_tm1", "dev_recent", "trend_past", "sd_past", "level_t", "level_mean", "background_t", "background_chg"]
    WCOL = HIST + LCN + [c + "_rate" for c in LCN] + ["built16"] + PSN               # own-cell built rate stays in W
    folds = block_folds(ev2, H, W, a.block, 5, 0).reshape(-1)
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block

    def dml(tr, seed=0, perm=None):
        """beta of y on U net of W: cross-fitted nuisances on spatial block folds of the training rows."""
        U = tr["U"].values.copy()
        if perm is not None: U = perm(tr, U)
        ry, ru = np.zeros(len(tr)), np.zeros(len(tr)); fo = folds[tr["cell"].values]
        Xw = tr[WCOL].values; yv = tr["y"].values
        for k in range(5):
            te = fo == k; trn = ~te
            if not te.any(): continue
            ry[te] = yv[te] - lgbm(Xw[trn], yv[trn], seed).predict(Xw[te])
            ru[te] = U[te] - lgbm(Xw[trn], U[trn], seed + 1).predict(Xw[te])
        beta = (ru * ry).sum() / (ru * ru).sum()
        return beta, ry, ru, U

    def beta_ci(tr, ry, ru, reps):
        g = bid[tr["cell"].values]; ub = np.unique(g); ix = {u: np.where(g == u)[0] for u in ub}; rng = np.random.default_rng(7); bs = []
        for _ in range(reps):
            s = np.concatenate([ix[u] for u in rng.choice(ub, len(ub))]); bs.append((ru[s] * ry[s]).sum() / (ru[s] ** 2).sum())
        return np.percentile(bs, [2.5, 97.5])

    def permU(tr, U):
        rng = np.random.default_rng(11); out = U.copy()
        for t in tr["t"].unique():                                       # same permutation of cells within each origin
            k = np.where(tr["t"].values == t)[0]; out[k] = U[k][rng.permutation(len(k))]
        return out

    def fit_models(tr, seed=0):
        M = {}
        M["LGBM history only"] = lgbm(tr[HIST].values, tr["y"].values, seed)
        M["LGBM W (history+plants+land-cover levels)"] = lgbm(tr[WCOL].values, tr["y"].values, seed)
        b, *_ = dml(tr, seed); M["_beta"] = b
        M["HYBRID g(W)+beta*U"] = lgbm(tr[WCOL].values, tr["y"].values - b * tr["U"].values, seed)
        bn, _, _, Un = dml(tr, seed, permU); M["_beta_null"] = bn
        M["NULL hybrid (U permuted)"] = (lgbm(tr[WCOL].values, tr["y"].values - bn * Un, seed), bn)
        M["full LGBM (W+U free)"] = lgbm(tr[WCOL + ["U"]].values, tr["y"].values, seed)
        M["full LGBM, U monotone +"] = lgbm(tr[WCOL + ["U"]].values, tr["y"].values, seed, mono=[0] * len(WCOL) + [1])
        return M

    def predict(M, te):
        P = {"no change": np.zeros(len(te)), "past-trend persistence": te["persist"].values,
             "LGBM history only": M["LGBM history only"].predict(te[HIST].values),
             "LGBM W (history+plants+land-cover levels)": M["LGBM W (history+plants+land-cover levels)"].predict(te[WCOL].values)}
        P["HYBRID g(W)+beta*U"] = M["HYBRID g(W)+beta*U"].predict(te[WCOL].values) + M["_beta"] * te["U"].values
        mn, bn = M["NULL hybrid (U permuted)"]
        P["NULL hybrid (U permuted)"] = mn.predict(te[WCOL].values) + bn * te["U"].values      # scored on REAL U
        P["full LGBM (W+U free)"] = M["full LGBM (W+U free)"].predict(te[WCOL + ["U"]].values)
        P["full LGBM, U monotone +"] = M["full LGBM, U monotone +"].predict(te[WCOL + ["U"]].values)
        P["  land-use term beta*U alone"] = M["_beta"] * te["U"].values
        return P

    def score(h, t_test, setting, scale, o, preds, cells):
            scopes = {"all": np.ones(len(cells), bool), "Tamil Nadu": reg[cells] == "Tamil Nadu", "Karnataka+Kerala+Andhra": np.isin(reg[cells], NEIGH),
                      "beyond plants & LC conflicts": ~plantz[cells] & ~lcc[cells]}
            for sc, m in scopes.items():
                ii = np.where(m & np.isfinite(o))[0]
                if len(ii) < 50: continue
                g = bid[cells[ii]]; ub = np.unique(g); ix = {u: np.where(g == u)[0] for u in ub}
                BOOT = [np.concatenate([ix[u] for u in rngb.choice(ub, len(ub))]) for _ in range(a.reps)]
                oo = o[ii]; mse0 = np.mean(oo ** 2)
                for nm, p in preds.items():
                    pp = p[ii]; r = cr(oo, pp)
                    res.append(dict(h=h, test_origin=t_test, target=f"{t_test + 1}" + (f"-{t_test + h}" if h > 1 else ""), setting=setting, scale=scale, scope=sc,
                                    model=nm, n=len(ii), r=r, R2=1 - np.mean((oo - pp) ** 2) / np.var(oo), skill_vs_no_change=1 - np.mean((oo - pp) ** 2) / mse0))
                for x1, x0 in (("HYBRID g(W)+beta*U", "LGBM W (history+plants+land-cover levels)"), ("HYBRID g(W)+beta*U", "NULL hybrid (U permuted)"),
                               ("full LGBM (W+U free)", "LGBM W (history+plants+land-cover levels)")):
                    p1, p0 = preds[x1][ii], preds[x0][ii]
                    d = lambda s: np.mean((oo[s] - p0[s]) ** 2) - np.mean((oo[s] - p1[s]) ** 2)
                    bs = np.array([d(s) for s in BOOT])
                    gaps.append(dict(h=h, test_origin=t_test, setting=setting, scale=scale, scope=sc, model=x1, minus=x0, r_gap=cr(oo, p1) - cr(oo, p0),
                                     mse_gain_pct_of_mse=100 * d(np.arange(len(ii))) / np.mean((oo - p0) ** 2),
                                     mse_gain_lo=np.percentile(bs, 2.5), mse_gain_hi=np.percentile(bs, 97.5), p_le_0=float((bs <= 0).mean())))

    tests = [(1, 2022), (1, 2023), (1, 2024), (2, 2022), (2, 2023)]
    D_ = {(t, h): design(t, h) for h in (1, 2) for t in range(2020, 2026)}
    res, gaps, betas = [], [], []
    rngb = np.random.default_rng(5); cr = lambda o, p: np.corrcoef(o, p)[0, 1] if np.std(p) > 0 else np.nan
    for h, t_test in tests:
        trn_or = [t for t in range(2020, t_test) if t + h <= t_test]
        if not trn_or or t_test + h > 2025: continue
        tr = pd.concat([D_[(t, h)] for t in trn_or]); te = D_[(t_test, h)]
        for setting in ("time", "time+space"):
            preds = {}
            if setting == "time":
                M = fit_models(tr); P = predict(M, te); preds = P
                b, ry, ru, _ = dml(tr); lo, hi = beta_ci(tr, ry, ru, a.reps)
                r_tn = tr["cell"].map(lambda c: reg[c] == "Tamil Nadu").values
                for nm, m in (("all", np.ones(len(tr), bool)), ("Tamil Nadu", r_tn), ("Karnataka+Kerala+Andhra", ~r_tn)):
                    bb = (ru[m] * ry[m]).sum() / (ru[m] ** 2).sum(); l2, h2 = beta_ci(tr[m], ry[m], ru[m], a.reps)
                    betas.append(dict(h=h, train_origins=str(trn_or), scope=nm, rows=int(m.sum()), beta_pct_per_pp=bb, CI95_lo=l2, CI95_hi=h2,
                                      beta_null=M["_beta_null"] if nm == "all" else np.nan))
            else:
                fo_te = folds[te["cell"].values]; preds = {}
                for k in range(5):
                    hold = (folds == k) & ev; buf = dilate(hold.reshape(H, W), 2).reshape(-1)
                    trk = tr[~buf[tr["cell"].values]]; M = fit_models(trk, seed=k); mk = fo_te == k
                    Pk = predict(M, te[mk])
                    for nm, v in Pk.items():
                        preds.setdefault(nm, np.full(len(te), np.nan)); preds[nm][mk] = v
            cells = te["cell"].values
            for scale in a.scales:
              if scale > 1:
                rr = scale // 2; sm = lambda x: boxmean(np.where(ev, np.bincount(cells, np.nan_to_num(x), N), 0).reshape(H, W), ev2.astype(float), rr).reshape(-1)[cells]
                o = sm(te["y"].values); preds_s = {k_: sm(p_) for k_, p_ in preds.items()}
              else: o = te["y"].values; preds_s = preds
              score(h, t_test, setting, scale, o, preds_s, cells)
            log(f"h={h} test origin {t_test} {setting} done ({(time.time() - t0) / 60:.1f} min)")
    res, gaps, betas = pd.DataFrame(res), pd.DataFrame(gaps), pd.DataFrame(betas)
    # ---- forecast product: train on every origin whose target is observed, forecast 2026-27 from origin 2025
    h = 2; tr = pd.concat([D_[(t, h)] for t in range(2020, 2024)]); M = fit_models(tr)
    b, ry, ru, _ = dml(tr); blo, bhi = beta_ci(tr, ry, ru, a.reps)
    fc = {}
    for scen, mult in (("trend", 1.0), ("fast growth (2x built rate)", 2.0)):
        te = design(2025, h, mult); P = predict(M, te); fc[scen] = (te, P)
    te0, P0 = fc["trend"]; te1, P1 = fc["fast growth (2x built rate)"]
    out = pd.DataFrame({"cell": te0["cell"].values, "region": reg[te0["cell"].values], "lon": lon[te0["cell"].values], "lat": lat[te0["cell"].values],
                        "fc_2026_27_pct": P0["HYBRID g(W)+beta*U"], "land_use_part_pct": P0["  land-use term beta*U alone"],
                        "fc_fast_pct": P1["HYBRID g(W)+beta*U"], "fc_W_only_pct": P0["LGBM W (history+plants+land-cover levels)"],
                        "U_pp": te0["U"].values, "plant_zone": plantz[te0["cell"].values]})
    out.to_parquet(f"{a.out}/forecast_2026_27.parquet")
    summ = out.groupby("region")[["fc_2026_27_pct", "land_use_part_pct", "fc_fast_pct"]].agg(["mean", lambda s: np.percentile(s, 95)]).round(3)
    sites = []
    for nm, (sx, sy) in SITES.items():
        k = (np.abs(out.lon - sx) < 0.12) & (np.abs(out.lat - sy) < 0.12)
        if k.sum(): sites.append(dict(site=nm, cells=int(k.sum()), fc_pct=out.fc_2026_27_pct[k].mean(), land_use_part_pct=out.land_use_part_pct[k].mean(),
                                      fast_pct=out.fc_fast_pct[k].mean(), U_pp=out.U_pp[k].mean()))
    sites = pd.DataFrame(sites).sort_values("fc_pct", ascending=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(18, 7)); ext = [lon.min(), lon.max(), lat.min(), lat.max()]
        for k_, (col, ttl) in enumerate((("fc_2026_27_pct", "Forecast local NO$_2$ change 2026-27 vs 2024-25 (%)"),
                                         ("land_use_part_pct", "of which: land-use growth term (%)"), ("fc_fast_pct", "Fast-growth scenario (%)"))):
            g = np.full(N, np.nan); g[out.cell.values] = out[col].values; v = np.nanpercentile(np.abs(g), 98)
            im = ax[k_].imshow(g.reshape(H, W), cmap="RdBu_r", vmin=-v, vmax=v, extent=ext, origin="upper"); ax[k_].set_title(ttl); fig.colorbar(im, ax=ax[k_], shrink=0.7)
        fig.tight_layout(); fig.savefig(f"{a.out}/forecast_maps.png", dpi=110)
    except Exception as e: log(f"map failed: {e}")
    res.to_csv(f"{a.out}/forecast_skill.csv", index=False); gaps.to_csv(f"{a.out}/forecast_gaps.csv", index=False); betas.to_csv(f"{a.out}/land_use_beta.csv", index=False)
    json.dump({"args": vars(a), "beta_final": b, "beta_final_CI": [blo, bhi], "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    keep = ["no change", "past-trend persistence", "LGBM history only", "LGBM W (history+plants+land-cover levels)", "HYBRID g(W)+beta*U",
            "NULL hybrid (U permuted)", "full LGBM (W+U free)", "full LGBM, U monotone +", "  land-use term beta*U alone"]
    print("\n=== Forecast skill of local NO2 change (%), strictly forward; R2 and MSE skill vs 'no change' ===")
    for (hh, to, st, scl), g in res.groupby(["h", "test_origin", "setting", "scale"]):
        print(f"\n-- horizon {hh} y, origin {to} (target {g.target.iloc[0]}), {st}, scale {scl}x{scl} cells")
        print(g.pivot_table(index="model", columns="scope", values=["r", "skill_vs_no_change"]).reindex(keep).round(3).to_string())
    print("\n=== Land-use contribution: paired block-bootstrap gaps (MSE gain > 0 = better) ===\n" + gaps.round(4).to_string(index=False))
    print("\n=== Land-use effect beta (% local NO2 per pp built-up growth within 16 km), double ML, net of NO2 history/plants/levels ===\n"
          + betas.round(3).to_string(index=False))
    print(f"\nfinal forecast model (origins 2020-2023, h=2): beta {b:.3f} (95% {blo:.3f}-{bhi:.3f})")
    print("\n=== Forecast 2026-27 vs 2024-25 by region (mean, p95) ===\n" + summ.to_string())
    print("\n=== Sites ===\n" + sites.round(2).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v39"); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--min_obs", type=int, default=15); ap.add_argument("--block", type=int, default=8); ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--plants", default=""); ap.add_argument("--plant_km", type=float, default=30.0); ap.add_argument("--lc_conflict", default="")
    ap.add_argument("--exclude_growth", action="store_true"); ap.add_argument("--scales", type=int, nargs="+", default=[1, 3, 5])
    main(ap.parse_args())
