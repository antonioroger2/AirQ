#!/usr/bin/env python3
"""landuse_v17.py - Kaggle version 17: NO2 forecasts at 5-120 days built on the land-use map.

Forecast (no per-pixel history, no ERA5, no weather):
  LU          log NO2(cell, t) = M(cell) + s(day of year of t)
                M = Sentinel-2 land-use map (version 14 LightGBM features, land cells only)
                s = ONE state-wide seasonal curve (3 harmonics), fitted on Tamil Nadu 2019-2024
  LU+state    LU + phi_h * A(origin)
                A = state-wide mean anomaly observed at the forecast origin (Tamil Nadu cells), damped by lead h

Tests on the frozen 2025-26 targets, leads 5/10/15/30/60/120 days (1/2/3/6/12/24 five-day windows):
  (a) Tamil Nadu cells: map is out-of-fold (44 km spatial blocks), compared with the per-pixel baselines
      that need each pixel's own history: persistence, per-pixel seasonal climatology, damped persistence.
  (b) Karnataka / Kerala / Andhra Pradesh cells never used in training (map trained on Tamil Nadu only,
      >= 20 km gap). Per-pixel baselines are impossible there in practice; the fair baselines are
      "Tamil Nadu mean x season" and "location kNN map x season". Per-pixel baselines are also shown as an
      ORACLE that uses the region's own history, to show the remaining gap.
  Shuffle check: Sentinel-2 feature rows permuted before predicting the map -> the LU score must drop.
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log
from landuse_v15 import design_sets
from landuse_v16 import regions_within, Model

LEADS = {5: 1, 10: 2, 15: 3, 30: 6, 60: 12, 120: 24}
NEIGH = ["Karnataka", "Kerala", "Andhra Pradesh"]


def harm(doy, k=3):
    w = 2 * np.pi * doy / 365.25
    return np.column_stack([np.ones_like(w)] + [f(j * w) for j in range(1, k + 1) for f in (np.sin, np.cos)])


def load_windows(s5p_dir, H, W, cells):
    import rasterio
    files = sorted(glob.glob(os.path.join(s5p_dir, "s5p_2*.tif")))
    dates = pd.to_datetime([os.path.basename(f)[4:12] for f in files], format="%Y%m%d")
    Y = np.full((len(files), len(cells)), np.nan, np.float32)
    for t, f in enumerate(files):
        with rasterio.open(f) as s: x = s.read(1).astype(np.float64)[:H, :W].reshape(-1)[cells]
        ok = np.isfinite(x) & (x > 0)
        Y[t, ok] = np.log(x[ok])
    return dates, Y


def fit_pixel_clim(Y, Hm, train):
    """per-pixel harmonic climatology (weighted least squares, vectorised)."""
    Yt = Y[train]; Ht = Hm[train]; Wt = np.isfinite(Yt).astype(float); Yz = np.nan_to_num(Yt)
    A = np.einsum("tk,tn,tl->nkl", Ht, Wt, Ht) + 1e-6 * np.eye(Ht.shape[1])
    b = np.einsum("tk,tn->nk", Ht, Wt * Yz)
    return np.linalg.solve(A, b[..., None])[..., 0]                       # N x K


def last_valid(Y, o):
    """value at origin o, or the most recent valid value before it (persistence)."""
    v = Y[o].copy(); k = o - 1
    while np.isnan(v).any() and k >= 0 and o - k <= 6:
        m = np.isnan(v); v[m] = Y[k][m]; k -= 1
    return v


def score(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) < 50: return dict(n=int(len(y)), R2=np.nan, median_abs_pct_err=np.nan, bias=np.nan)
    return dict(n=int(len(y)), R2=float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                median_abs_pct_err=float(np.median(np.abs(np.exp(p - y) - 1)) * 100), bias=float((p - y).mean()))


def main(a):
    os.makedirs(a.out, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir)
    rows, cols_ = np.mgrid[:H, :W]
    lon = tf5.c + (cols_ + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    s2cells = np.zeros(H * W, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon, lat)
    landm = s2cells & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8)
    cells = np.where(landm)[0]; r_c = reg[cells]
    dates, Y = load_windows(a.s5p_dir, H, W, cells)
    log(f"{len(dates)} windows {dates[0].date()}..{dates[-1].date()}, {len(cells)} land cells")
    doy = dates.dayofyear.values.astype(float); Hm = harm(doy)
    yr = dates.year.values
    map_years = (yr >= a.y0) & (yr <= a.y1)                                 # long-term mean for the map: 2019-2023
    fit_years = (yr >= a.y0) & (yr <= a.fit_end)                            # season / damping fit: 2019-2024
    test_t = np.where(dates >= pd.Timestamp(a.test_start))[0]
    nobs = np.isfinite(Y[map_years]).sum(0)
    ybar = np.where(nobs >= a.min_obs, np.nanmean(Y[map_years], 0), np.nan)
    ok = np.isfinite(ybar)
    tn = (r_c == "Tamil Nadu") & ok
    # ---------------------------------------------------------------- maps
    allcols = design_sets(feat)["s2_all"]
    Xs2 = feat[allcols].values[cells]; Xgeo = feat[["lon", "lat"]].values[cells]
    M = {k: np.full(len(cells), np.nan) for k in ("LU", "LU_shuffled", "location", "TNmean")}
    # (a) Tamil Nadu: out-of-fold map, 44 km blocks, 2-cell buffer
    tn2d = np.zeros(H * W, bool); tn2d[cells[tn]] = True; tn2d = tn2d.reshape(H, W)
    fold = block_folds(tn2d, H, W, a.block, 5, 0).reshape(-1)[cells]
    rng = np.random.default_rng(0)
    for f in range(5):
        te = tn & (fold == f)
        te2d = np.zeros(H * W, bool); te2d[cells[te]] = True
        trm = tn & ~dilate(te2d.reshape(H, W), 2).reshape(-1)[cells]
        mdl = Model("lgbm_all").fit(Xs2[trm], ybar[trm])
        M["LU"][te] = mdl.predict(Xs2[te])
        M["LU_shuffled"][te] = mdl.predict(Xs2[te][rng.permutation(te.sum())])
        M["location"][te] = Model("geo_knn").fit(Xgeo[trm], ybar[trm]).predict(Xgeo[te])
        M["TNmean"][te] = ybar[trm].mean()
    # (b) neighbours: trained on all Tamil Nadu cells, tested >= 20 km away
    gap = dilate(tn2d, a.gap_cells).reshape(-1)[cells]
    nb = np.isin(r_c, NEIGH) & ok & ~gap
    mdl = Model("lgbm_all").fit(Xs2[tn], ybar[tn])
    M["LU"][nb] = mdl.predict(Xs2[nb]); M["LU_shuffled"][nb] = mdl.predict(Xs2[nb][rng.permutation(nb.sum())])
    M["location"][nb] = Model("geo_knn").fit(Xgeo[tn], ybar[tn]).predict(Xgeo[nb]); M["TNmean"][nb] = ybar[tn].mean()
    log(f"maps ready: {tn.sum()} TN cells (out-of-fold), {nb.sum()} neighbour cells")
    # ---------------------------------------------------------------- state-wide seasonal curve (TN, 2019-2024)
    anom_tn = Y[:, tn] - ybar[tn]                                          # observed anomalies of TN training cells
    s_obs = np.nanmean(anom_tn, 1)
    fit = fit_years & np.isfinite(s_obs)
    cs = np.linalg.lstsq(Hm[fit], s_obs[fit], rcond=None)[0]; season = Hm @ cs
    # state anomaly at each window: mean over TN cells of (obs - ybar - season), uses only TN observations
    A = s_obs - season
    phi_state = {}
    for d, h in LEADS.items():
        t = np.arange(h, len(dates)); m = fit[t] & fit[t - h] & np.isfinite(A[t]) & np.isfinite(A[t - h])
        phi_state[d] = float((A[t - h][m] * A[t][m]).sum() / (A[t - h][m] ** 2).sum())
    # ---------------------------------------------------------------- per-pixel baselines (need pixel history)
    Cp = fit_pixel_clim(Y, Hm, fit_years)                                  # N x K
    clim = Hm @ Cp.T                                                       # T x N
    phi_px = {}
    an = Y - clim
    for d, h in LEADS.items():
        t = np.arange(h, len(dates)); m = fit[t] & fit[t - h]
        x0 = an[t - h][m]; x1 = an[t][m]; v = np.isfinite(x0) & np.isfinite(x1)
        phi_px[d] = float((x0[v] * x1[v]).sum() / (x0[v] ** 2).sum())
    log("season and damping fitted:", {"phi_state": phi_state, "phi_pixel": phi_px})
    # ---------------------------------------------------------------- forecasts on 2025-26 targets
    res, perwin = [], []
    sets = {"(a) Tamil Nadu (map out-of-fold)": tn, "(b) unseen Karnataka+Kerala+Andhra": nb,
            **{f"(b) unseen {g}": nb & (r_c == g) for g in NEIGH}}
    for d, h in LEADS.items():
        tt = test_t[test_t - h >= 0]
        preds = {k: [] for k in ("LU x season", "LU x season + state anomaly", "LU_shuffled x season",
                                 "location map x season", "TN mean x season",
                                 "pixel persistence", "pixel climatology", "pixel damped persistence")}
        obs = []
        for t in tt:
            o = t - h
            obs.append(Y[t])
            preds["LU x season"].append(M["LU"] + season[t])
            preds["LU x season + state anomaly"].append(M["LU"] + season[t] + (phi_state[d] * A[o] if np.isfinite(A[o]) else 0))
            preds["LU_shuffled x season"].append(M["LU_shuffled"] + season[t])
            preds["location map x season"].append(M["location"] + season[t])
            preds["TN mean x season"].append(M["TNmean"] + season[t])
            preds["pixel persistence"].append(last_valid(Y, o))
            preds["pixel climatology"].append(clim[t])
            x0 = last_valid(an, o)
            preds["pixel damped persistence"].append(clim[t] + phi_px[d] * np.nan_to_num(x0))
        obs = np.array(obs)
        for sname, msk in sets.items():
            if msk.sum() < 10: continue
            for k, P in preds.items():
                P = np.array(P)
                oracle = k.startswith("pixel") and sname.startswith("(b)")
                res.append(dict(set=sname, lead_days=d, forecast=k + (" [ORACLE: uses own history]" if oracle else ""),
                                cells=int(msk.sum()), windows=len(tt), **score(obs[:, msk].ravel(), P[:, msk].ravel())))
                if k in ("LU x season", "pixel climatology", "location map x season") and d == 30:
                    sp = [np.corrcoef(obs[i, msk][np.isfinite(obs[i, msk])], P[i, msk][np.isfinite(obs[i, msk])])[0, 1]
                          for i in range(len(tt)) if np.isfinite(obs[i, msk]).sum() > 30]
                    perwin.append(dict(set=sname, forecast=k, mean_spatial_corr_per_window=float(np.nanmean(sp)), windows=len(sp)))
        log(f"lead {d} d scored on {len(tt)} target windows")
    res = pd.DataFrame(res); res.to_csv(f"{a.out}/forecast_scores.csv", index=False)
    pd.DataFrame(perwin).to_csv(f"{a.out}/spatial_corr_per_window.csv", index=False)
    pd.DataFrame({"date": dates, "season": season, "state_anomaly": A}).to_csv(f"{a.out}/state_season.csv", index=False)
    json.dump({"args": vars(a), "phi_state": phi_state, "phi_pixel": phi_px}, open(f"{a.out}/run_args.json", "w"), indent=1)
    for metric in ("R2", "median_abs_pct_err"):
        print(f"\n=== NO2 forecast {metric} on 2025-26 targets (log scale, pooled over cells x windows) ===")
        print(res.pivot_table(index=["set", "forecast"], columns="lead_days", values=metric).round(3).to_string())
    print("\n=== Mean spatial correlation per window (lead 30 d) ===\n", pd.DataFrame(perwin).round(3).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v17")
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--fit_end", type=int, default=2024); ap.add_argument("--test_start", default="2025-01-01")
    ap.add_argument("--min_obs", type=int, default=40); ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--gap_cells", type=int, default=4)
    main(ap.parse_args())
