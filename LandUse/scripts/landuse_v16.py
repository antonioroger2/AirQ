#!/usr/bin/env python3
"""landuse_v16.py - Kaggle version 16: land-only cells, models that can extrapolate, judged on transfer out of Tamil Nadu.

NO2 only (CO is terrain-driven, SO2 archive is zero-clamped and inconsistent: see Kaggle version 15 data checks).
Reuses the Kaggle version 14 per-cell Sentinel-2 features. No weather / ERA5 / gas history / calendar / lon-lat
in any land-use model.

Changes against version 15
  * sea cells removed: cell centre must fall inside an India / Sri Lanka admin polygon and be < 80 % water
  * compact, interpretable feature set: built-up (log), edge density, NDVI, NDBI, water, bare, NDVI seasonality,
    each at cell / 16 / 38 / 60 / 104 km scale
  * models
      lgbm_all       version 14 model (330 features)            - reference
      lgbm_mono      compact features, monotone increasing in built-up and edge density, heavily regularised
      ridge          linear on the compact features              - can extrapolate beyond the training range
      hybrid         ridge + monotone boosted residual           - extrapolates, keeps non-linear detail
      geo_knn        location only                               - baseline
  * primary test: train on Tamil Nadu only, test Karnataka / Kerala / Andhra Pradesh (Sri Lanka reported apart)
  * range compression measured directly (spread ratio, slope of prediction on truth, towns pred/true)
  * scenarios: share of vegetation converted to built-up in the cell and its 16 km ring
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, s5p_target, cell_index, dilate, block_folds, metrics, r2, log
from landuse_v15 import NE_URL, NE_URL_2, TOWNS, design_sets

SCALES = ["", "r1_", "r3_", "r5_", "r9_"]
BASE = ["s0_frac_built", "s0_frac_edge", "s0_mean_NDVI", "s0_mean_NDBI", "s0_frac_water", "s0_frac_bare", "d_mean_NDVI"]
MONO = {"s0_frac_built": 1, "s0_frac_edge": 1}
OUT_REGIONS = ["Karnataka", "Kerala", "Andhra Pradesh", "Sri Lanka"]


def regions_within(lon, lat):
    import geopandas as gpd
    try: ne = gpd.read_file(NE_URL)
    except Exception as e:
        log("Natural Earth CDN failed, trying GitHub mirror:", e); ne = gpd.read_file(NE_URL_2)
    ne = ne[ne.admin.isin(["India", "Sri Lanka"])][["name", "admin", "geometry"]].to_crs(4326)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon.reshape(-1), lat.reshape(-1)), crs=4326)
    j = gpd.sjoin(pts, ne, how="left", predicate="within"); j = j[~j.index.duplicated()]
    nm = j["name"].reindex(range(lon.size)).values; ad = j["admin"].reindex(range(lon.size)).values
    lab = np.full(lon.size, "sea/other", dtype=object)
    for i in range(lon.size):
        if not isinstance(ad[i], str): continue
        if nm[i] in ("Tamil Nadu", "Puducherry", "Pondicherry"): lab[i] = "Tamil Nadu"
        elif ad[i] == "Sri Lanka": lab[i] = "Sri Lanka"
        elif nm[i] in ("Karnataka", "Kerala", "Andhra Pradesh"): lab[i] = nm[i]
        else: lab[i] = "India other"
    return lab


def compact(feat):
    cols, mono = [], []
    X = {}
    for s in SCALES:
        for b in BASE:
            c = s + b
            v = feat[c].values.astype(float)
            if b == "s0_frac_built": v = np.log(np.clip(v, 0, 1) + 0.005)     # log built-up: multiplicative effect
            X[c] = v; cols.append(c); mono.append(MONO.get(b, 0))
    return pd.DataFrame(X), cols, mono


class Model:
    def __init__(self, kind, mono=None, seed=0):
        self.kind, self.mono, self.seed = kind, mono, seed

    def _lgbm(self, n_est, leaves, mcs, lr, mono):
        import lightgbm as lgb
        kw = dict(n_estimators=n_est, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=self.seed, n_jobs=4, verbose=-1)
        if mono is not None: kw.update(monotone_constraints=mono, monotone_constraints_method="advanced")
        return lgb.LGBMRegressor(**kw)

    def _ridge(self):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 21)))

    def fit(self, X, y):
        self.med = np.nan_to_num(np.nanmedian(X, 0))
        if self.kind in ("ridge", "hybrid", "geo_knn"): X = np.where(np.isnan(X), self.med, X)
        if self.kind == "lgbm_all":
            from landuse_v12 import make_model
            self.m = make_model("lgbm", self.seed).fit(X, y)
        elif self.kind == "lgbm_mono":
            self.m = self._lgbm(500, 15, 100, 0.03, self.mono).fit(X, y)
        elif self.kind == "ridge":
            self.m = self._ridge().fit(X, y)
        elif self.kind == "hybrid":
            self.m = self._ridge().fit(X, y)
            self.res = self._lgbm(300, 15, 100, 0.03, self.mono).fit(X, y - self.m.predict(X))
        elif self.kind == "geo_knn":
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.m = make_pipeline(StandardScaler(), KNeighborsRegressor(10, weights="distance")).fit(X, y)
        return self

    def predict(self, X):
        if self.kind in ("ridge", "hybrid", "geo_knn"):
            X = np.where(np.isnan(X), self.med, X)
        p = self.m.predict(X)
        return p + self.res.predict(X) if self.kind == "hybrid" else p


def score(y, p):
    e = p - y
    d = metrics(y, p)
    d.update(bias=float(e.mean()), median_abs_pct_err=float(np.median(np.abs(np.exp(e) - 1)) * 100),
             p90_abs_pct_err=float(np.quantile(np.abs(np.exp(e) - 1), .9) * 100),
             spread_ratio=float(p.std() / y.std()),                                  # < 1: predictions compressed
             slope_pred_on_true=float(np.cov(p, y)[0, 1] / y.var()))                 # 1 = no range compression
    return d


def main(a):
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir)
    rows, cols_ = np.mgrid[:H, :W]
    lon = tf5.c + (cols_ + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    s2cells = np.zeros(H * W, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon, lat)
    water = feat["s0_frac_water"].values
    tgt, nobs = s5p_target(a.s5p_dir, a.y0, a.y1, H, W)
    no2 = tgt[0].reshape(-1); ok_t = (nobs[0].reshape(-1) >= a.min_obs) & (no2 > 0)
    landm = s2cells & ok_t & (reg != "sea/other") & (water < a.max_water)
    removed = dict(v14_cells=int((s2cells & ok_t).sum()), sea_or_outside=int((s2cells & ok_t & (reg == "sea/other")).sum()),
                   mostly_water=int((s2cells & ok_t & (reg != "sea/other") & (water >= a.max_water)).sum()), kept=int(landm.sum()))
    log("land mask:", removed, pd.Series(reg[landm]).value_counts().to_dict())
    vi = np.where(landm)[0]; y = np.log(no2[vi]); r_v = reg[vi]
    C, ccols, mono = compact(feat)
    allcols = design_sets(feat)["s2_all"]
    X = {"geo_knn": feat[["lon", "lat"]].values[vi], "lgbm_all": feat[allcols].values[vi],
         "lgbm_mono": C.values[vi], "ridge": C.values[vi], "hybrid": C.values[vi]}
    models = list(X)
    mk = lambda k, seed=0: Model(k, mono if k in ("lgbm_mono", "hybrid") else None, seed)
    valid2d = landm.reshape(H, W)
    # ------------------------------------------------------------------ 1. primary: train TN only, test neighbours
    tr = r_v == "Tamil Nadu"
    tn2d = np.zeros(H * W, bool); tn2d[vi[tr]] = True; tn2d = tn2d.reshape(H, W)
    gap = dilate(tn2d, a.gap_cells).reshape(-1)[vi]; far = dilate(tn2d, a.far_cells).reshape(-1)[vi]
    fitted = {k: mk(k).fit(X[k][tr], y[tr]) for k in models}
    P = {k: fitted[k].predict(X[k]) for k in models}
    res, towns, levels = [], [], []
    groups = {**{g: r_v == g for g in OUT_REGIONS}, "Karnataka+Kerala+Andhra": np.isin(r_v, OUT_REGIONS[:3])}
    for g, base in groups.items():
        for sub, m in (("gap>=20km", base & ~gap), ("far>=50km", base & ~far)):
            if m.sum() < 15: continue
            for k in models:
                res.append(dict(region=g, subset=sub, model=k, n=int(m.sum()), **score(y[m], P[k][m])))
    for k in models:
        res.append(dict(region="Tamil Nadu (training cells)", subset="fit", model=k, n=int(tr.sum()), **score(y[tr], P[k][tr])))
    pos = {c: i for i, c in enumerate(vi)}
    for t, (x_, y_) in TOWNS.items():
        c, inn = cell_index(np.array([x_]), np.array([y_]), tf5, H, W)
        if not inn[0] or c[0] not in pos or r_v[pos[c[0]]] == "Tamil Nadu": continue
        i = pos[c[0]]
        towns.append(dict(town=t, region=r_v[i], NO2_true=float(np.exp(y[i])),
                          **{f"ratio_{k}": float(np.exp(P[k][i] - y[i])) for k in models}))
    m = np.isin(r_v, OUT_REGIONS[:3]) & ~gap
    q = pd.qcut(y[m], 5, labels=["q1 cleanest", "q2", "q3", "q4", "q5 most polluted"])
    for k in models:
        e = P[k][m] - y[m]
        for lev in q.categories:
            mm = np.asarray(q == lev)
            levels.append(dict(model=k, level=lev, n=int(mm.sum()), median_ratio_pred_over_true=float(np.median(np.exp(e[mm]))),
                               MAE_log=float(np.abs(e[mm]).mean())))
    log("out-of-state done")
    # ridge coefficients (TN-trained): interpretable dose-response
    rg = fitted["ridge"].m
    coef = rg[-1].coef_ / rg[0].scale_
    coefs = pd.DataFrame({"feature": ccols, "coef_per_unit": coef, "std_coef": rg[-1].coef_})
    coefs["NO2_pct_per_doubling_builtup"] = np.where(coefs.feature.str.endswith("frac_built"), (np.exp(coefs.coef_per_unit * np.log(2)) - 1) * 100, np.nan)
    # ------------------------------------------------------------------ 2. block CV on land cells (all regions)
    blk, gapfit = [], []
    for block in a.blocks:
        for seed in range(a.seeds):
            fold = block_folds(valid2d, H, W, block, 5, seed)
            PP = {k: np.full(len(vi), np.nan) for k in models}; fit_r2 = {k: [] for k in models}
            for f in range(5):
                te = fold.reshape(-1)[vi] == f
                trm = ~dilate((fold == f) & valid2d, 2).reshape(-1)[vi]
                for k in models:
                    mdl = mk(k, seed).fit(X[k][trm], y[trm]); PP[k][te] = mdl.predict(X[k][te])
                    if seed == 0: fit_r2[k].append(r2(y[trm], mdl.predict(X[k][trm])))
            for k in models:
                blk.append(dict(block_km=round(block * 5.5), seed=seed, model=k, **score(y, PP[k])))
                if seed == 0: gapfit.append(dict(block_km=round(block * 5.5), model=k, R2_train=float(np.mean(fit_r2[k])), R2_heldout=r2(y, PP[k])))
        log(f"block {block * 5.5:.0f} km done")
    # ------------------------------------------------------------------ 3. scenarios with the TN+all-land hybrid
    best = mk("hybrid").fit(X["hybrid"], y); Xc = X["hybrid"]; p0 = best.predict(Xc)
    ci = {c: i for i, c in enumerate(ccols)}
    fb = feat["s0_frac_built"].values[vi]
    ref = np.nanmedian(C.values[vi][fb >= np.nanquantile(fb, .95)], 0)
    veg_local = {s: feat[s + "s0_frac_veg"].values[vi] for s in ("", "r1_")}
    built_local = {s: feat[s + "s0_frac_built"].values[vi] for s in ("", "r1_")}
    fr = feat[[f"s0_frac_{c}" for c in ("built", "veg", "water", "bare")]].values[vi]
    dom = np.array(["built", "veg", "water", "bare"])[np.nan_to_num(fr).argmax(1)]
    scen, per_cell = [], {"cell": vi, "region": r_v, "dominant": dom, "NO2_pred_now": np.exp(p0)}
    for alpha in (0.10, 0.25, 0.50):
        Xs = Xc.copy()
        for s in ("", "r1_"):
            nb = np.clip(built_local[s] + alpha * np.nan_to_num(veg_local[s]), 0, 1)       # convert alpha of vegetation to built-up
            Xs[:, ci[s + "s0_frac_built"]] = np.log(nb + 0.005)
            for b in ("s0_frac_edge", "s0_mean_NDVI", "s0_mean_NDBI", "d_mean_NDVI"):          # surface moves towards built-up
                j = ci[s + b]; Xs[:, j] = (1 - alpha) * Xc[:, j] + alpha * ref[j]
        dp = (np.exp(best.predict(Xs) - p0) - 1) * 100
        per_cell[f"dNO2_pct_veg{int(alpha * 100)}_to_built"] = dp
        for cl in ("veg", "bare", "built", "ALL"):
            mm = np.ones(len(dp), bool) if cl == "ALL" else dom == cl
            if mm.sum() < 10: continue
            scen.append(dict(veg_converted=alpha, current_class=cl, n=int(mm.sum()), median_dNO2_pct=float(np.median(dp[mm])),
                             p10=float(np.quantile(dp[mm], .1)), p90=float(np.quantile(dp[mm], .9)), frac_increase=float((dp[mm] > 0).mean())))
    # ------------------------------------------------------------------ outputs
    res = pd.DataFrame(res); blk = pd.DataFrame(blk)
    res.to_csv(f"{a.out}/outofstate.csv", index=False); pd.DataFrame(towns).to_csv(f"{a.out}/towns.csv", index=False)
    pd.DataFrame(levels).to_csv(f"{a.out}/compression_by_level.csv", index=False); coefs.to_csv(f"{a.out}/ridge_coefficients.csv", index=False)
    blk.to_csv(f"{a.out}/blockcv.csv", index=False); pd.DataFrame(gapfit).to_csv(f"{a.out}/overfit_gap.csv", index=False)
    pd.DataFrame(scen).to_csv(f"{a.out}/scenarios.csv", index=False); pd.DataFrame(per_cell).to_parquet(f"{a.out}/scenario_per_cell.parquet")
    pd.DataFrame({"cell": vi, "region": r_v, "y_log": y, **{f"pred_TNonly_{k}": P[k] for k in models}}).to_parquet(f"{a.out}/predictions_TNonly.parquet")
    json.dump({"args": vars(a), "land_mask": removed}, open(f"{a.out}/run_args.json", "w"), indent=1)
    print("\n=== LAND MASK ===\n", removed, "\n", pd.Series(reg[landm]).value_counts().to_string())
    show = ["n", "R2", "spearman", "median_abs_pct_err", "bias", "spread_ratio", "slope_pred_on_true"]
    print("\n=== TRAIN TAMIL NADU ONLY -> TEST NEIGHBOURS (NO2) ===")
    print(res.set_index(["region", "subset", "model"])[show].round(3).to_string())
    print("\n=== Towns outside TN: predicted / true ===\n", pd.DataFrame(towns).round(3).to_string(index=False))
    print("\n=== Range compression by pollution level (Karnataka+Kerala+Andhra, gap>=20km) ===")
    print(pd.DataFrame(levels).pivot_table(index="level", columns="model", values="median_ratio_pred_over_true").round(3).to_string())
    print("\n=== Ridge (TN-trained): NO2 % per doubling of built-up, by scale ===")
    print(coefs.dropna(subset=["NO2_pct_per_doubling_builtup"]).round(3).to_string(index=False))
    print("\n=== Block CV on land cells (R2, mean over seeds) ===")
    print(blk.groupby(["block_km", "model"])[["R2", "median_abs_pct_err", "spread_ratio"]].mean().round(3).to_string())
    print("\n=== Overfit gap ===\n", pd.DataFrame(gapfit).round(3).to_string(index=False))
    print("\n=== Scenario: share of vegetation converted to built-up (cell + 16 km ring), NO2 % change ===")
    print(pd.DataFrame(scen).round(2).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v16")
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--min_obs", type=int, default=40)
    ap.add_argument("--max_water", type=float, default=0.8)
    ap.add_argument("--gap_cells", type=int, default=4); ap.add_argument("--far_cells", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    main(ap.parse_args())
