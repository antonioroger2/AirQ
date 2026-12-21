#!/usr/bin/env python3
"""landuse_v15.py - Kaggle version 15: verify the data, test generalisation outside Tamil Nadu, land-use scenarios.

Reuses the per-cell Sentinel-2 + terrain features built by Kaggle version 14 (landuse_v12.py), so no imagery is re-read.
Rule unchanged: no weather / ERA5 / gas history / calendar features in any model.

  1. data checks   - is the Sentinel-5P target physically sane, complete and reproducible?
  2. out-of-state  - train on Tamil Nadu cells only, test on Karnataka / Kerala / Andhra / Sri Lanka cells
                     (never seen, 20 km gap to any training cell), plus strict ablations:
                       * S2 without the 60 km and 104 km context rings ("local land use")
                       * S2 cell-only (no rings)
                       * kNN on the 104 km ring only (does the ring act as a location fingerprint?)
  3. block CV      - the same ablations under spatial block CV, with train-vs-test R2 gap (overfit check)
  4. deviation     - error in real units by pollution level and at named cities (under-prediction of peaks)
  5. scenarios     - if a cell's land surface moves towards built-up (10/25/50 %), how does predicted NO2 change?
                     A cross-sectional (space-for-time) sensitivity, NOT a validated forecast.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import (GASES, CITIES, SOURCES, s5p_grid, s5p_target, cell_index, dilate, block_folds, metrics,
                         make_model, r2, log)

NE_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip"
NE_URL_2 = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson"
TN_LIKE = {"Tamil Nadu", "Puducherry", "Pondicherry"}
REGIONS = {"Karnataka": ("India", "Karnataka"), "Kerala": ("India", "Kerala"),
           "Andhra Pradesh": ("India", "Andhra Pradesh"), "Sri Lanka": ("Sri Lanka", None)}
TOWNS = {"Bengaluru": (77.59, 12.97), "Mysuru": (76.64, 12.30), "Kolar": (78.13, 13.14), "Kochi": (76.27, 9.93),
         "Thiruvananthapuram": (76.95, 8.52), "Palakkad": (76.65, 10.78), "Chittoor": (79.10, 13.22),
         "Jaffna": (80.01, 9.66), **CITIES}


# ----------------------------------------------------------------------------- 1. data checks
def verify_data(s5p_dir, H, W, y0, y1, land, lon, lat, tf5):
    files = sorted(glob.glob(os.path.join(s5p_dir, "s5p_2*.tif")))
    import rasterio
    with rasterio.open(files[0]) as s:
        meta = dict(n_files=len(files), first=os.path.basename(files[0]), last=os.path.basename(files[-1]),
                    bands=s.count, dtype=str(s.dtypes[0]), nodata=s.nodata, shape=f"{s.height}x{s.width}")
    log("S5P inventory:", meta)
    yrs = sorted({int(os.path.basename(f)[4:8]) for f in files})
    per_year = {}; stats = []; yearly = {}
    for yr in yrs:
        fy = [f for f in files if int(os.path.basename(f)[4:8]) == yr]
        sm = np.zeros((3, H, W)); n = np.zeros((3, H, W)); raw = [[] for _ in range(3)]
        zero = np.zeros(3); neg = np.zeros(3); fin = np.zeros(3); tot = 0
        for f in fy:
            with rasterio.open(f) as s: x = s.read().astype(np.float64)[:3, :H, :W]
            for g in range(3):
                v = x[g][land]; ok = np.isfinite(v) & (v > -1e3)
                tot_g = v.size; fin[g] += ok.sum(); zero[g] += (v[ok] == 0).sum(); neg[g] += (v[ok] < 0).sum()
                raw[g].append(v[ok & (v != 0)][::7])
            tot += land.sum()
            ok = np.isfinite(x) & (x > -1e3); ok[:2] &= x[:2] > 0
            sm += np.where(ok, x, 0); n += ok
        per_year[yr] = len(fy); yearly[yr] = (sm / np.maximum(n, 1), n)
        for g, gas in enumerate(GASES):
            r = np.concatenate(raw[g]) if raw[g] else np.array([np.nan])
            stats.append(dict(year=yr, gas=gas, windows=len(fy), finite_frac=fin[g] / max(tot, 1),
                              zero_frac=zero[g] / max(fin[g], 1), neg_frac=neg[g] / max(fin[g], 1),
                              p01=np.nanquantile(r, .01), p50=np.nanquantile(r, .5), p99=np.nanquantile(r, .99),
                              land_mean=float(np.nanmean(np.where(yearly[yr][1][g] > 0, yearly[yr][0][g], np.nan)[land]))))
    stats = pd.DataFrame(stats)
    # expected physical ranges (mol/m2): tropospheric NO2 ~1e-6..5e-4, total CO ~0.015..0.06, SO2 ~-1e-3..2e-3
    expect = {"NO2": (1e-6, 5e-4), "CO": (0.015, 0.06), "SO2": (-2e-3, 3e-3)}
    rng_ok = []
    for gas, (lo, hi) in expect.items():
        s = stats[stats.gas == gas]
        rng_ok.append(dict(gas=gas, expected=f"{lo:g}..{hi:g}", median_p50=s.p50.median(),
                           in_range=bool((s.p50.between(lo, hi)).all()), zero_frac=s.zero_frac.mean(), neg_frac=s.neg_frac.mean()))
    # reproducibility: odd vs even years, and first vs second half (log for NO2/CO)
    rep = []
    for g, gas in enumerate(GASES):
        def mean_of(ys):
            sm = sum(yearly[y][0][g] * yearly[y][1][g] for y in ys if y in yearly); n = sum(yearly[y][1][g] for y in ys if y in yearly)
            return sm / np.maximum(n, 1), n
        use = [y for y in yrs if y0 <= y <= y1]
        for name, A, B in [("odd vs even years", use[0::2], use[1::2]), ("first vs second half", use[:len(use) // 2], use[len(use) // 2:])]:
            (ma, na), (mb, nb) = mean_of(A), mean_of(B)
            m = land & (na >= 10) & (nb >= 10)
            a_, b_ = ma[m], mb[m]
            if gas != "SO2": ok = (a_ > 0) & (b_ > 0); a_, b_ = np.log(a_[ok]), np.log(b_[ok])
            from scipy.stats import spearmanr
            rep.append(dict(gas=gas, split=name, years_a=str(A), years_b=str(B), n=len(a_), R2_b_from_a=r2(b_, a_),
                            pearson=float(np.corrcoef(a_, b_)[0, 1]), spearman=float(spearmanr(a_, b_)[0])))
    rep = pd.DataFrame(rep)
    # spatial correlogram of the log NO2 target: how far does the map stay correlated?
    tgt, nobs = s5p_target(s5p_dir, y0, y1, H, W)
    m = land & (nobs[0] >= 40); yl = np.where(m, np.log(np.where(tgt[0] > 0, tgt[0], np.nan)), np.nan)
    cor = []
    for lag in (1, 2, 4, 8, 16, 32):
        for ax in (0, 1):
            a_ = yl; b_ = np.roll(yl, lag, ax); ok = np.isfinite(a_) & np.isfinite(b_)
            if ax == 0: ok[:lag] = False
            else: ok[:, :lag] = False
            cor.append(dict(lag_cells=lag, lag_km=round(lag * 5.0), axis="N-S" if ax == 0 else "E-W", n=int(ok.sum()),
                            corr=float(np.corrcoef(a_[ok], b_[ok])[0, 1])))
    cor = pd.DataFrame(cor)
    # sanity: known towns vs land median (NO2)
    med = np.nanmedian(np.where(m, tgt[0], np.nan))
    san = []
    for t, (x, yv) in TOWNS.items():
        c, inn = cell_index(np.array([x]), np.array([yv]), tf5, H, W)
        if inn[0] and m.reshape(-1)[c[0]]:
            san.append(dict(town=t, NO2=float(tgt[0].reshape(-1)[c[0]]), ratio_to_land_median=float(tgt[0].reshape(-1)[c[0]] / med),
                            windows=int(nobs[0].reshape(-1)[c[0]])))
    return meta, stats, pd.DataFrame(rng_ok), rep, cor, pd.DataFrame(san), tgt, nobs


# ----------------------------------------------------------------------------- 2. regions
def assign_regions(lon, lat):
    import geopandas as gpd
    from shapely.geometry import Point
    try: ne = gpd.read_file(NE_URL)
    except Exception as e:
        log("Natural Earth CDN failed, trying GitHub mirror:", e); ne = gpd.read_file(NE_URL_2)
    ne = ne[["name", "admin", "geometry"]]
    ne = ne[ne.admin.isin(["India", "Sri Lanka"])].to_crs(4326)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon.reshape(-1), lat.reshape(-1)), crs=4326)
    j = gpd.sjoin_nearest(pts.to_crs(3857), ne.to_crs(3857), how="left", max_distance=6000)
    j = j[~j.index.duplicated()]
    lab = np.full(lon.size, "other", dtype=object)
    nm = j["name"].reindex(range(lon.size)).values; ad = j["admin"].reindex(range(lon.size)).values
    for i in range(lon.size):
        if not isinstance(ad[i], str): continue
        if nm[i] in TN_LIKE: lab[i] = "Tamil Nadu"
        elif ad[i] == "Sri Lanka": lab[i] = "Sri Lanka"
        elif nm[i] in ("Karnataka", "Kerala", "Andhra Pradesh"): lab[i] = nm[i]
    return lab.reshape(lon.shape)


def design_sets(feat):
    s2 = [c for c in feat.columns if c[:3] in ("s0_", "s1_", "d_m", "d_f") or c.startswith(("r1_", "r3_", "r5_", "r9_"))]
    local = [c for c in s2 if not c.startswith(("r5_", "r9_"))]
    cell = [c for c in s2 if not c.startswith(("r1_", "r3_", "r5_", "r9_"))]
    ring9 = [c for c in s2 if c.startswith("r9_")]
    dem = ["elev_mean", "elev_std", "elev_max"]
    return {"geo_knn": ["lon", "lat"], "geo_dem": ["lon", "lat"] + dem, "dem_only": dem,
            "s2_all": s2, "s2_local_le38km": local, "s2_cell_only": cell, "s2_local_dem": local + dem,
            "knn_ring104_only": ring9}


def fit_pred(name, Xtr, ytr, Xte, seed=0):
    if name == "mean": return np.full(len(Xte), ytr.mean())
    if name.startswith("knn") or name == "geo_knn":
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), KNeighborsRegressor(10, weights="distance")).fit(Xtr, ytr).predict(Xte)
    return make_model("lgbm", seed).fit(Xtr, ytr).predict(Xte)


def deviation(y, p, logscale):
    e = p - y
    d = dict(bias=float(e.mean()))                       # MAE already comes from metrics()
    if logscale:
        d["median_abs_pct_err"] = float(np.median(np.abs(np.exp(e) - 1)) * 100)
        d["p90_abs_pct_err"] = float(np.quantile(np.abs(np.exp(e) - 1), .9) * 100)
    return d


def main(a):
    os.makedirs(a.out, exist_ok=True)
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir)
    rows, cols_ = np.mgrid[:H, :W]
    lon = tf5.c + (cols_ + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    land = np.zeros(H * W, bool); land[np.load(a.land_cells)] = True; land = land.reshape(H, W)
    assert len(feat) == H * W, "feature table does not match the S5P grid"
    # ---------------------------------------------------------------- 1. data checks
    meta, stats, rng_ok, rep, cor, san, tgt, nobs = verify_data(a.s5p_dir, H, W, a.y0, a.y1, land, lon, lat, tf5)
    stats.to_csv(f"{a.out}/check_s5p_by_year.csv", index=False); rng_ok.to_csv(f"{a.out}/check_s5p_ranges.csv", index=False)
    rep.to_csv(f"{a.out}/check_reproducibility.csv", index=False); cor.to_csv(f"{a.out}/check_correlogram.csv", index=False)
    san.to_csv(f"{a.out}/check_towns.csv", index=False)
    s2nan = feat[[c for c in feat.columns if c.startswith("s0_")]].values[land.reshape(-1)]
    s2chk = dict(cells=int(land.sum()), s2_nan_frac=float(np.isnan(s2nan).mean()),
                 blue_refl_median=float(np.nanmedian(feat["s0_mean_B2"].values[land.reshape(-1)])),
                 blue_refl_p99=float(np.nanquantile(feat["s0_mean_B2"].values[land.reshape(-1)], .99)),
                 nir_refl_median=float(np.nanmedian(feat["s0_mean_B8"].values[land.reshape(-1)])))
    json.dump({"inventory": meta, "sentinel2": s2chk}, open(f"{a.out}/check_inventory.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\n=== DATA CHECK 1: inventory ===\n", json.dumps({"inventory": meta, "sentinel2": s2chk}, indent=1, default=str))
    print("\n=== DATA CHECK 2: physical range (mol/m2), zeros, negatives ===\n", rng_ok.to_string(index=False))
    print("\n=== DATA CHECK 3: per-year values (look for jumps, e.g. processor change 2021-22, 2020 lockdown) ===\n",
          stats.round(8).to_string(index=False))
    print("\n=== DATA CHECK 4: reproducibility of the target map (ceiling for any model) ===\n", rep.round(3).to_string(index=False))
    print("\n=== DATA CHECK 5: spatial correlogram of log NO2 ===\n", cor.round(3).to_string(index=False))
    print("\n=== DATA CHECK 6: towns, NO2 vs land median ===\n", san.round(3).to_string(index=False))
    # ---------------------------------------------------------------- 2. regions
    reg = assign_regions(lon, lat)
    rc = pd.Series(reg[land]).value_counts(); log("cells by region:", rc.to_dict())
    pd.DataFrame({"cell": np.arange(H * W), "region": reg.reshape(-1)}).to_parquet(f"{a.out}/cell_regions.parquet")
    D = design_sets(feat)
    out_res, out_dev, out_town, out_blk, out_gap, scen = [], [], [], [], [], []
    for p_i, gas in enumerate(GASES):
        logscale = gas in ("NO2", "CO")
        valid = land & (nobs[p_i] >= a.min_obs)
        if logscale: valid &= tgt[p_i] > 0
        vflat = valid.reshape(-1); vi = np.where(vflat)[0]
        y = tgt[p_i].reshape(-1)[vi]; y = np.log(y) if logscale else y
        X = {k: feat[c].values[vi] for k, c in D.items()}
        r_v = reg.reshape(-1)[vi]
        tn = valid & (reg == "Tamil Nadu")
        gap = dilate(tn, a.gap_cells).reshape(-1)[vi]; far = dilate(tn, a.far_cells).reshape(-1)[vi]
        tr = r_v == "Tamil Nadu"
        preds = {}
        for k in ["mean"] + list(D):
            Xk = X[k] if k != "mean" else X["geo_knn"]
            preds[k] = fit_pred(k, Xk[tr], y[tr], Xk)
        for region in list(REGIONS) + ["ALL outside TN"]:
            base = (r_v == region) if region != "ALL outside TN" else np.isin(r_v, list(REGIONS))
            for subset, msk in (("gap>=20km", base & ~gap), ("far>=50km", base & ~far)):
                if msk.sum() < 15: continue
                for k, p in preds.items():
                    out_res.append(dict(gas=gas, region=region, subset=subset, model=k, n=int(msk.sum()),
                                        **metrics(y[msk], p[msk]), **deviation(y[msk], p[msk], logscale),
                                        skill_vs_TNmean=1 - np.abs(p[msk] - y[msk]).mean() / np.abs(preds["mean"][msk] - y[msk]).mean()))
        # in-TN fit check (training score) for overfit gap
        for k in ("s2_all", "s2_local_le38km"):
            out_gap.append(dict(gas=gas, model=k, where="Tamil Nadu (training cells)", R2=r2(y[tr], preds[k][tr])))
        # deviation by pollution level outside TN
        msk = np.isin(r_v, list(REGIONS)) & ~gap
        if msk.sum() > 50:
            q = pd.qcut(y[msk], 5, labels=["q1 lowest", "q2", "q3", "q4", "q5 highest"])
            for k in ("geo_knn", "s2_all", "s2_local_le38km", "s2_local_dem"):
                e = preds[k][msk] - y[msk]
                for lev in q.categories:
                    mm = (q == lev)
                    out_dev.append(dict(gas=gas, test="train TN -> outside TN", model=k, level=lev, n=int(mm.sum()),
                                        bias=float(e[mm].mean()), MAE=float(np.abs(e[mm]).mean()),
                                        median_ratio_pred_over_true=float(np.median(np.exp(e[mm]))) if logscale else np.nan))
        # towns (outside TN from the TN-only model)
        cell_pos = {c: i for i, c in enumerate(vi)}
        for t, (x_, y_) in TOWNS.items():
            c, inn = cell_index(np.array([x_]), np.array([y_]), tf5, H, W)
            if not inn[0] or c[0] not in cell_pos: continue
            i = cell_pos[c[0]]
            if r_v[i] == "Tamil Nadu": continue
            out_town.append(dict(gas=gas, town=t, region=r_v[i], true=float(y[i]),
                                 **{f"ratio_{k}": float(np.exp(preds[k][i] - y[i])) if logscale else float(preds[k][i] - y[i])
                                    for k in ("geo_knn", "s2_all", "s2_local_le38km", "s2_local_dem")}))
        log(f"{gas}: out-of-state done ({int((~tr).sum())} cells outside TN, {int(tr.sum())} TN training cells)")
        # ---------------------------------------------------------------- 3. block CV ablations + overfit gap
        for block in a.blocks:
            for seed in range(a.seeds):
                fold = block_folds(valid, H, W, block, 5, seed)
                P = {k: np.full(len(vi), np.nan) for k in ["geo_knn", "s2_all", "s2_local_le38km", "s2_cell_only", "knn_ring104_only", "s2_local_dem"]}
                trfit = []
                for f in range(5):
                    te = fold.reshape(-1)[vi] == f
                    trm = ~dilate((fold == f) & valid, 2).reshape(-1)[vi]
                    for k in P:
                        if k == "s2_all" and seed == 0:
                            m = make_model("lgbm", seed).fit(X[k][trm], y[trm]); P[k][te] = m.predict(X[k][te])
                            trfit.append(r2(y[trm], m.predict(X[k][trm])))
                        else:
                            P[k][te] = fit_pred(k, X[k][trm], y[trm], X[k][te], seed)
                for k, p in P.items():
                    out_blk.append(dict(gas=gas, block_km=round(block * 5.5), seed=seed, model=k, **metrics(y, p), **deviation(y, p, logscale)))
                if trfit:
                    out_gap.append(dict(gas=gas, model="s2_all", where=f"block CV {round(block * 5.5)} km: train folds", R2=float(np.mean(trfit))))
                    out_gap.append(dict(gas=gas, model="s2_all", where=f"block CV {round(block * 5.5)} km: held-out", R2=r2(y, P["s2_all"])))
        log(f"{gas}: block-CV ablations done")
        # ---------------------------------------------------------------- 5. scenarios (NO2 only)
        if gas == "NO2":
            cols = D["s2_local_le38km"]
            Xl = feat[cols].values[vi]
            mdl = make_model("lgbm", 0).fit(Xl, y)
            b = feat["s0_frac_built"].values[vi]
            urban_ref = np.nanmedian(Xl[b >= np.nanquantile(b, .95)], 0)          # typical heavily built-up cell
            local_idx = [i for i, c in enumerate(cols) if not c.startswith(("r1_", "r3_"))]
            ring1_idx = [i for i, c in enumerate(cols) if c.startswith("r1_")]
            p0 = mdl.predict(Xl)
            fr = feat[[f"s0_frac_{c}" for c in ("built", "veg", "water", "bare")]].values[vi]
            dom = np.array(["built", "veg", "water", "bare"])[np.nan_to_num(fr).argmax(1)]
            per_cell = {"cell": vi, "region": r_v, "dominant": dom, "NO2_now_pred": np.exp(p0)}
            for alpha in (0.10, 0.25, 0.50):
                for scope, idx in (("cell only", local_idx), ("cell + 16 km ring", local_idx + ring1_idx)):
                    Xs = Xl.copy(); Xs[:, idx] = (1 - alpha) * Xl[:, idx] + alpha * urban_ref[idx]
                    dp = (np.exp(mdl.predict(Xs) - p0) - 1) * 100
                    if scope == "cell + 16 km ring": per_cell[f"dNO2_pct_a{int(alpha * 100)}"] = dp
                    for cl in ("built", "veg", "bare", "water", "ALL"):
                        mm = np.ones(len(dp), bool) if cl == "ALL" else dom == cl
                        if mm.sum() < 10: continue
                        scen.append(dict(alpha_towards_urban=alpha, scope=scope, current_class=cl, n=int(mm.sum()),
                                         median_dNO2_pct=float(np.median(dp[mm])), p90_dNO2_pct=float(np.quantile(dp[mm], .9)),
                                         frac_cells_increase=float((dp[mm] > 0).mean())))
            pd.DataFrame(per_cell).to_parquet(f"{a.out}/scenario_per_cell_NO2.parquet")
    res = pd.DataFrame(out_res); res.to_csv(f"{a.out}/outofstate_results.csv", index=False)
    pd.DataFrame(out_dev).to_csv(f"{a.out}/deviation_by_level.csv", index=False)
    pd.DataFrame(out_town).to_csv(f"{a.out}/outofstate_towns.csv", index=False)
    blk = pd.DataFrame(out_blk); blk.to_csv(f"{a.out}/blockcv_ablations.csv", index=False)
    pd.DataFrame(out_gap).to_csv(f"{a.out}/overfit_gap.csv", index=False)
    pd.DataFrame(scen).to_csv(f"{a.out}/scenarios_NO2.csv", index=False)
    print("\n=== OUT OF STATE: train Tamil Nadu only, test neighbours (gap >= 20 km). R2 ===")
    print(res[res.subset == "gap>=20km"].pivot_table(index=["gas", "region", "n"], columns="model", values="R2").round(3).to_string())
    print("\n=== OUT OF STATE: median |% error| (NO2/CO) ===")
    print(res[(res.subset == "gap>=20km") & res.gas.isin(["NO2", "CO"])].pivot_table(index=["gas", "region"], columns="model", values="median_abs_pct_err").round(1).to_string())
    print("\n=== OUT OF STATE: far >= 50 km. R2 ===")
    print(res[res.subset == "far>=50km"].pivot_table(index=["gas", "region", "n"], columns="model", values="R2").round(3).to_string())
    print("\n=== Towns outside TN: predicted / true (TN-only model) ===\n", pd.DataFrame(out_town).round(3).to_string(index=False))
    print("\n=== Deviation by pollution level outside TN ===\n", pd.DataFrame(out_dev).round(3).to_string(index=False))
    print("\n=== Block CV ablations (R2 mean over seeds) ===")
    print(blk.groupby(["gas", "block_km", "model"]).R2.mean().unstack().round(3).to_string())
    print("\n=== Overfit gap (R2 on training cells vs held-out) ===\n", pd.DataFrame(out_gap).round(3).to_string(index=False))
    print("\n=== Scenario: cell surface moved towards built-up (NO2, % change) ===\n", pd.DataFrame(scen).round(2).to_string(index=False))
    json.dump(vars(a), open(f"{a.out}/run_args.json", "w"), indent=1)
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True)
    ap.add_argument("--features", required=True, help="cell_features.parquet from Kaggle version 14")
    ap.add_argument("--land_cells", required=True, help="land_cells.npy: cell ids used in version 14")
    ap.add_argument("--out", default="/kaggle/working/landuse_v15")
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--min_obs", type=int, default=40)
    ap.add_argument("--gap_cells", type=int, default=4, help="~20 km gap between TN training cells and test cells")
    ap.add_argument("--far_cells", type=int, default=10, help="~50 km")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    main(ap.parse_args())
