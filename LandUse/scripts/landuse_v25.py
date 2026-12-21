#!/usr/bin/env python3
"""landuse_v25.py - Kaggle version 25: the growth effect with POWER-PLANT controls (is Tamil Nadu masked by point sources?).

Version 23: the growth effect is robust over all cells (C2: 0.34-0.45 %/yr per pp/yr) but not significant within Tamil
Nadu alone (0.08-0.17). Hypothesis: Tamil Nadu's local NO2 trends are dominated by large thermal power plants (Neyveli,
Mettur, Tuticorin, North Chennai / Ennore, Vallur, Melamaruthur, ITPCL), which land cover cannot see. Test:
  C4 = C2 + thermal-plant exposure (capacity x exp(-d / s), s = 10, 25, 50 km; WRI Global Power Plant Database v1.3)
  exclusion: drop cells within 30 km of any thermal plant >= 500 MW, then re-estimate per region
  diagnostic: mean local NO2 trend in plant zones vs elsewhere.
Plant data are an external static control only (not a model input, not used in projections).

Original version 23 description follows.
landuse_v23.py - the GROWTH EFFECT, identified with controls, placebos and its spatial reach.

Version 22 showed that a flexible trend model's skill comes mostly from STATIC land cover (the NULL with land-cover trends
swapped between cells scored nearly as well as the real model: r 0.14 vs 0.17), and that it did not transfer from Tamil
Nadu to the neighbouring states. The robust, growth-specific result was simpler: the built-area trend within 16 km
predicts the local NO2 trend with a monotone dose-response (0.54 %/yr NO2 per pp/yr of built area, 95 % CI 0.26-0.80;
positive in all three windows).

Version 23 asks whether that effect survives the obvious confounders and how far it reaches, in a longitudinal
land-use-regression framing (outcome = per-cell local NO2 trend; exposure = built-area trend):
  controls  C0 none | C1 + NO2 level (and squared) | C2 + static land cover (class means, cell + rings)
            | C3 + time-invariant Sentinel-2 (20 principal components)
  placebo exposures: trends of water and trees (no plausible NO2 source)
  spatial reach: built-area trend in the cell, 5-16, 16-38, 38-60, 60-104 km annuli entered jointly
  machine-learning check: paired block bootstrap of (LightGBM with trends) minus (NULL with trends swapped)
  projection to the horizon from the controlled effect (C2), with its bootstrap interval, per region and site.
All intervals: 44 km block bootstrap (1000 reps). Outcome windows: NO2 2019-2023, 2019-2025, 2019-2022.
Rules: no NO2 history as an INPUT to any predictive model; NO2 level appears only as a CONTROL in C1-C3 (a confounder
check, as in version 20-22), never in projections.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log, boxmean
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within
from landuse_v20 import s5p_year, logmean
from landuse_v21 import CLASSES, NEIGH, SITES, io_years, slope
from landuse_v22 import ring, fit_predict

LCN = [f"lc_{nm}" for nm in CLASSES.values()]


GPPD = "https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database/global_power_plant_database.csv"


def thermal_plants(path=""):
    df = pd.read_csv(path or GPPD, low_memory=False)
    df = df[(df.country == "IND") & df.primary_fuel.isin(["Coal", "Gas", "Oil"]) & df.latitude.between(6, 16) & df.longitude.between(74, 82)]
    return df[["name", "primary_fuel", "capacity_mw", "latitude", "longitude", "commissioning_year"]].reset_index(drop=True)


def main(a):
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    lcy = list(range(2019, 2024)); lc = io_years(lcy, tf5, H, W, a, a.out)
    L = {y: lc[y][LCN].values.astype(float) for y in lcy}; npx = {y: lc[y]["lc_npx"].values for y in lcy}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in lcy]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in lcy])
    no2y = list(range(2019, 2026)); st = {y: s5p_year(a.s5p_dir, y, H, W) for y in no2y}
    yl, nn = {}, {}
    for y in no2y: yl[y], nn[y] = logmean(st[y])
    ev = (s2cells & has_lc & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8)
          & np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in no2y]))
    ev2 = ev.reshape(H, W); w2 = ev2.astype(float); idx = np.where(ev)[0]; rg = reg[ev]
    log(f"evaluated cells {ev.sum()}")
    pl = thermal_plants(a.plants); pl.to_csv(f"{a.out}/thermal_plants.csv", index=False)
    D = np.hypot((lon[ev][:, None] - pl.longitude.values[None]) * 108, (lat[ev][:, None] - pl.latitude.values[None]) * 111)   # km
    PS = np.column_stack([np.log1p((pl.capacity_mw.values[None] * np.exp(-D / s_)).sum(1)) for s_ in (10, 25, 50)])
    near = (D[:, pl.capacity_mw.values >= 500] < 30).any(1)
    log(f"thermal plants: {len(pl)} ({int((pl.capacity_mw >= 500).sum())} >= 500 MW); evaluated cells within 30 km of a big plant: {near.sum()}")
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LOC = {y: loc(yl[y]) for y in no2y}
    ybar = np.mean([yl[y] for y in lcy], 0)
    bm = lambda v, r: boxmean(np.where(ev, v, 0).reshape(H, W), w2, r).reshape(-1)
    def annuli(v):
        """mean of v in the cell, and in annuli 1 (5-16 km), 1-3 (16-38), 3-5 (38-60), 5-9 (60-104) via box sums."""
        def bsum(g, r):
            k = 2 * r + 1; c = np.pad(np.pad(g, r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]).reshape(-1)
        S = {r: bsum(np.where(ev, v, 0).reshape(H, W), r) for r in (1, 3, 5, 9)}; C = {r: bsum(w2, r) for r in (1, 3, 5, 9)}
        S[0] = np.where(ev, v, 0); C[0] = ev.astype(float); out = {}
        for (r0, r1), nm in zip(((0, 1), (1, 3), (3, 5), (5, 9)), ("5-16 km", "16-38 km", "38-60 km", "60-104 km")):
            out[nm] = (S[r1] - S[r0]) / np.maximum(C[r1] - C[r0], 1)
        out = {"cell": np.where(ev, v, 0), **out}
        return {k: loc(x)[ev] for k, x in out.items()}
    # static controls
    S2 = feat[design_sets(feat)["s2_all"]].values[ev]; S2 = np.nan_to_num((S2 - np.nanmean(S2, 0)) / (np.nanstd(S2, 0) + 1e-9))
    U, sv, _ = np.linalg.svd(S2 - S2.mean(0), full_matrices=False); PC = U[:, :20] * sv[:20]
    bid = (((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block)[ev]
    groups = [np.where(bid == u)[0] for u in np.unique(bid)]
    rng = np.random.default_rng(5); BOOT = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(a.reps)]
    def coef(y, X, k):
        """OLS coefficient(s) k of standardised-outcome-free regression y ~ 1 + X; with block-bootstrap CI."""
        A = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(A, y, rcond=None)[0][1:]
        bs = np.array([np.linalg.lstsq(A[ii], y[ii], rcond=None)[0][1:] for ii in BOOT])
        return b[k], np.percentile(bs[:, k], 2.5, axis=0), np.percentile(bs[:, k], 97.5, axis=0)
    targets = {"NO2 2019-2023": (lcy, lcy), "NO2 2019-2025": (no2y, lcy), "NO2 2019-2022": (lcy[:-1], lcy[:-1])}
    res, reach, plac, mlchk, keep, diag = [], [], [], [], {}, []
    for tname, (ys_no2, ys_lc) in targets.items():
        obs = 100 * slope(np.stack([LOC[y] for y in ys_no2]), np.array(ys_no2, float))[ev]           # % / yr
        t = np.array(ys_lc, float); LS = np.stack([L[y] for y in ys_lc])
        Lsl = 100 * ((t - t.mean())[:, None, None] * (LS - LS.mean(0))).sum(0) / ((t - t.mean()) ** 2).sum()   # pp / yr
        Lbar = LS.mean(0)
        b16 = {k: loc(bm(Lsl[:, j], 1))[ev] for j, k in enumerate(LCN)}
        MB = pd.DataFrame(Lbar, columns=[f"mean_{c}" for c in LCN]); MBr = ring(MB, H, W, ev2).values[ev]
        lvl = loc(ybar)[ev]
        ctrl = {"C0 none": np.zeros((ev.sum(), 0)), "C1 + NO2 level": np.column_stack([lvl, lvl ** 2]),
                "C2 + static land cover": np.column_stack([lvl, lvl ** 2, MBr]), "C3 + Sentinel-2 PCs": np.column_stack([lvl, lvl ** 2, MBr, PC]),
                "C4 = C2 + power plants": np.column_stack([lvl, lvl ** 2, MBr, PS])}
        diag.append(dict(target=tname, plant_zone_mean_trend=float(obs[near].mean()), plant_zone_se=float(obs[near].std() / np.sqrt(near.sum())),
                         elsewhere_mean_trend=float(obs[~near].mean()), elsewhere_se=float(obs[~near].std() / np.sqrt((~near).sum())),
                         TN_plant_zone_share=float(near[rg == "Tamil Nadu"].mean()), neighbour_plant_zone_share=float(near[np.isin(rg, NEIGH)].mean())))
        for scope, sm in {"all": np.ones(ev.sum(), bool), "Tamil Nadu": rg == "Tamil Nadu", "Karnataka+Kerala+Andhra": np.isin(rg, NEIGH),
                          "all, >30 km from big plants": ~near, "Tamil Nadu, >30 km from big plants": (rg == "Tamil Nadu") & ~near,
                          "neighbours, >30 km from big plants": np.isin(rg, NEIGH) & ~near}.items():
            sub = np.where(sm)[0]; pos = -np.ones(ev.sum(), int); pos[sub] = np.arange(len(sub))
            BOOT_s = [pos[ii][pos[ii] >= 0] for ii in BOOT]
            for cn, C in ctrl.items():
                X = np.column_stack([b16["lc_built"][sub], C[sub]]); y = obs[sub]
                A = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(A, y, rcond=None)[0][1]
                bs = np.array([np.linalg.lstsq(A[ii], y[ii], rcond=None)[0][1] for ii in BOOT_s])
                res.append(dict(target=tname, scope=scope, controls=cn, n=len(sub), effect_pct_per_pp=b,
                                CI95_lo=np.percentile(bs, 2.5), CI95_hi=np.percentile(bs, 97.5), p_le_0=float((bs <= 0).mean())))
                if scope == "all" and cn == "C2 + static land cover": keep[tname] = (b, bs, Lsl, obs)
        # placebo exposures (C2 controls, all cells), each entered alone
        for cls in ("lc_built", "lc_water", "lc_trees", "lc_crops", "lc_rangeland"):
            b, lo_, hi_ = coef(obs, np.column_stack([b16[cls], ctrl["C2 + static land cover"]]), 0)
            plac.append(dict(target=tname, exposure=f"{cls[3:]} trend within 16 km", effect_pct_per_pp=b, CI95_lo=lo_, CI95_hi=hi_))
        # spatial reach (C2 controls): annuli entered jointly
        an = annuli(Lsl[:, LCN.index("lc_built")]); K = list(an)
        b, lo_, hi_ = coef(obs, np.column_stack([*[an[k] for k in K], ctrl["C2 + static land cover"]]), np.arange(len(K)))
        for k, bb, l_, h_ in zip(K, b, lo_, hi_): reach.append(dict(target=tname, zone=k, effect_pct_per_pp=bb, CI95_lo=l_, CI95_hi=h_))
        log(f"{tname}: regressions done ({(time.time() - t0) / 60:.1f} min)")
        # machine-learning check: LightGBM trends+means vs NULL (trends swapped), paired block bootstrap of the r gap
        if False:
            TR = pd.DataFrame(Lsl, columns=[f"trend_{c}" for c in LCN]); perm = np.random.default_rng(11).permutation(idx)
            TRn = TR.copy(); TRn.iloc[idx] = TR.iloc[perm].values
            Xr = np.hstack([ring(TR, H, W, ev2).values, ring(MB, H, W, ev2).values]); Xn = np.hstack([ring(TRn, H, W, ev2).values, ring(MB, H, W, ev2).values])
            Xm_only = ring(MB, H, W, ev2).values
            yfull = np.full(N, np.nan); yfull[ev] = obs
            P = {k: np.zeros(N) for k in ("real", "null", "means only")}
            from concurrent.futures import ProcessPoolExecutor
            jobs, meta = [], []
            for sd in range(a.seeds):
                fold = block_folds(ev2, H, W, a.block, 5, sd).reshape(-1)
                for f in range(5):
                    te = ev & (fold == f); tr = ev & ~dilate((fold == f).reshape(H, W) & ev2, 2).reshape(-1)
                    for k, Xm in (("real", Xr), ("null", Xn), ("means only", Xm_only)):
                        jobs.append(("lgbm", Xm[tr], yfull[tr], Xm[te], sd)); meta.append((k, te))
            with ProcessPoolExecutor(a.workers) as ex: outs = list(ex.map(fit_predict, jobs))
            for (k, te), o in zip(meta, outs): P[k][te] += o / a.seeds
            pr = {k: v[ev] for k, v in P.items()}
            cr = lambda o, p: np.corrcoef(o, p)[0, 1]
            for k in ("null", "means only"):
                gap = np.array([cr(obs[ii], pr["real"][ii]) - cr(obs[ii], pr[k][ii]) for ii in BOOT])
                mlchk.append(dict(comparison=f"LightGBM with real trends minus {k}", r_real=cr(obs, pr["real"]), r_other=cr(obs, pr[k]),
                                  gap=cr(obs, pr["real"]) - cr(obs, pr[k]), CI95_lo=np.percentile(gap, 2.5), CI95_hi=np.percentile(gap, 97.5)))
    res, reach, plac, mlchk, diag = map(pd.DataFrame, (res, reach, plac, mlchk, diag))
    diag.to_csv(f"{a.out}/plant_zone_diagnostic.csv", index=False)
    # projection from the controlled effect (C2, NO2 2019-2025 window = most NO2 years), continued to the horizon
    b, bs, Lsl, _ = keep["NO2 2019-2025"]; yrs = a.horizon - 2023
    # absolute (not local) built-area trend within 16 km drives the projection; local version used only for estimation
    x16abs = bm(Lsl[:, LCN.index("lc_built")], 1)[ev]
    pct = 100 * (np.exp(b / 100 * x16abs * yrs) - 1); lo = 100 * (np.exp(np.percentile(bs, 2.5) / 100 * x16abs * yrs) - 1)
    hi = 100 * (np.exp(np.percentile(bs, 97.5) / 100 * x16abs * yrs) - 1)
    proj = pd.DataFrame([dict(region=g, cells=int(m.sum()), built16_pp_per_yr=float(x16abs[m].mean()), mean_pct=float(pct[m].mean()),
                              CI95_lo=float(lo[m].mean()), CI95_hi=float(hi[m].mean()), p95_pct=float(np.percentile(pct[m], 95)))
                         for g, m in {"Tamil Nadu": rg == "Tamil Nadu", **{r_: rg == r_ for r_ in NEIGH}}.items() if m.any()])
    sites = []
    for nm, (cx, cy) in {**SITES, **{t_: v for t_, v in TOWNS.items() if t_ not in SITES}}.items():
        d = np.hypot((lon[ev] - cx) * 108, (lat[ev] - cy) * 111); m = d < 15
        if m.sum(): sites.append(dict(site=nm, cells=int(m.sum()), built16_pp_per_yr=float(x16abs[m].mean()), pct_to_horizon=float(pct[m].mean()),
                                      CI95_lo=float(lo[m].mean()), CI95_hi=float(hi[m].mean())))
    sites = pd.DataFrame(sites).sort_values("pct_to_horizon", ascending=False)
    grid = np.full(N, np.nan); grid[ev] = pct; np.save(f"{a.out}/projection_pct_grid.npy", grid.reshape(H, W))
    for nm, df in (("growth_effect", res), ("spatial_reach", reach), ("placebo_exposures", plac), 
                   ("projection_regions", proj), ("projection_sites", sites)): df.to_csv(f"{a.out}/{nm}.csv", index=False)
    json.dump({"args": vars(a), "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print("\n=== Growth effect: % per yr local NO2 trend per pp/yr built-area trend within 16 km (44 km block bootstrap) ===")
    print(res.round(3).to_string(index=False))
    print("\n=== Placebo exposures (controls C2): only built area should matter ===\n" + plac.round(3).to_string(index=False))
    print("\n=== Spatial reach of the built-area trend (annuli entered jointly, controls C2) ===\n" + reach.round(3).to_string(index=False))
    print("\n=== Plant-zone diagnostic: local NO2 trend (%/yr) within 30 km of >= 500 MW thermal plants vs elsewhere ===\n" + diag.round(3).to_string(index=False))
    print(f"\n=== Projection to {a.horizon} from the controlled effect (2019-2025 NO2, C2): built-area trend continued ===")
    print(proj.round(2).to_string(index=False)); print(sites.round(2).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v25"); ap.add_argument("--plants", default=""); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--horizon", type=int, default=2030); ap.add_argument("--min_obs", type=int, default=15)
    ap.add_argument("--block", type=int, default=8); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    main(ap.parse_args())
