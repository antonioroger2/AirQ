#!/usr/bin/env python3
"""landuse_v20.py - Kaggle version 20: version 19 re-run with BOTH years read from Sentinel-2 Collection 1.

Why: in version 19 the 2019 scenes from `sentinel-2-l2a` mixed processing baselines 02.1x and 05.00, so 2019 and 2023
land use did not match (built-up fraction 0.195 vs 0.058 on the same cells). `sentinel-2-c1-l2a` is reprocessed with
one processing chain for all years (2019: 05.00, 2023: 05.09, both offset -0.1), so 2019 -> 2023 differences are land,
not processing. Both years are re-read here with identical settings (dry <20 % cloud, monsoon <40 % cloud, SCL mask).
The raw (unharmonised) change is now the primary comparison; the median-shift version is kept as a check.

Version 19 design, unchanged otherwise:

Question: if land use grows (vegetation -> built-up), how does NO2 respond, and can the model be trusted for that?

The emission-dispersion network (EDN, version 18) maps Sentinel-2 land use -> per-cell emission -> learned spread.
It is trained cross-sectionally (places), so a growth projection is space-for-time. Version 19 tests that assumption
against real change before using it.

1. Sentinel-2 for the EARLY year (default 2019, dry Jan-Apr + monsoon Jun-Sep), read with the same pipeline as the
   2023 features (Earth Search L2A, 20 m, SCL mask, 3 clearest scenes per tile). Data checks: processing-baseline /
   offset flags, band medians early vs late. A per-feature median shift (harmonisation) removes sensor / processing
   drift; raw and harmonised are both reported.
2. Hindcast (44 km spatial blocks, out-of-fold): train on target = mean of early-year and late-year log NO2, input =
   late-year (2023) land use. Predicted change = f(X_2023) - f(X_2019). Observed change = log NO2(2023) - log NO2(2019).
   The training target is the symmetric mean, so its noise is (nearly) uncorrelated with the observed change.
   Both changes are made LOCAL: the ~104 km box mean is removed, which takes out the state-wide shift
   (meteorology of the year, Sentinel-5P processor upgrades).
   Comparators: model-free built-up gain, NO2 level alone (catches level-dependent processor bias), LightGBM,
   and a NULL where land-use change vectors are shuffled between cells (skill must vanish).
   Ceiling: change measured on odd windows vs even windows (split-half reliability).
3. Growth scenarios through the EDN trained on all land cells (5 members, spread reported):
   a) single-cell conversion of 300 vegetated Tamil Nadu cells 10 / 25 / 50 % of the way to a typical built-up cell;
   b) urban-fringe growth (10-30 km ring) around each city;
   c) trend projection to 2030: cells whose built-up fraction grew in BOTH seasons continue their 2019 -> 2023 change.
   (c) is conditional on the hindcast result and is labelled so.

Rules unchanged: no weather / ERA5 / gas history / coordinates / calendar in any model input.
"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import STAC, TN_BBOX, s5p_grid, dilate, block_folds, r2, log, tile_features, cell_table, add_context, boxmean, CITIES
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within, Model
from landuse_v18 import train_net

RINGS = ("r1_", "r3_", "r5_", "r9_")
DCOLS = ["mean_NDVI", "mean_NDBI", "frac_veg", "frac_bare"]
NEIGH = ["Karnataka", "Kerala", "Andhra Pradesh"]
SITES = {**CITIES, "Bengaluru": TOWNS["Bengaluru"]}


# ----------------------------------------------------------------------------- Sentinel-2, one year, Collection 1
def search_c(season, max_cloud, per_tile, collection):
    from pystac_client import Client
    items = list(Client.open(STAC).search(collections=[collection], bbox=TN_BBOX, datetime=season,
                                          query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=5000).items())
    tiles = {}
    for it in items: tiles.setdefault(it.properties.get("grid:code") or it.properties.get("s2:mgrs_tile"), []).append(it)
    pick = {t: sorted(v, key=lambda i: i.properties["eo:cloud_cover"])[:per_tile] for t, v in tiles.items()}
    log(f"{collection} {season}: {len(items)} scenes <{max_cloud}% cloud, {len(pick)} tiles, up to {per_tile} per tile")
    return pick


def build_year(a, tf5, H, W, tdir, year):
    seasons = [f"{year}-01-01/{year}-04-30", f"{year}-06-01/{year}-09-30"]
    tabs, npx, checks = [], [], []
    for si, season in enumerate(seasons):
        pick = search_c(season, (a.max_cloud, a.max_cloud_monsoon)[si], a.per_tile, a.collection)
        items = [it for v in pick.values() for it in v]
        flags = pd.Series([f"baseline={it.properties.get('s2:processing_baseline')} "
                           f"offset_applied={it.properties.get('earthsearch:boa_offset_applied')} "
                           f"red_offset={((it.assets['red'].extra_fields.get('raster:bands') or [{}])[0]).get('offset')}"
                           for it in items]).value_counts()
        log(f"season {season}: processing flags\n{flags.to_string()}")
        assert len(pick) >= a.min_tiles, f"only {len(pick)} tiles for {season} (need {a.min_tiles})"
        paths, t0 = [], time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(tile_features, t, it, tf5, H, W, tdir, f"c1y{year}s{si}"): t for t, it in pick.items()}
            for k, fu in enumerate(futs):
                try: paths.append(fu.result()); log(f"{year} season {si} tile {futs[fu]} done ({k + 1}/{len(futs)}, {time.time() - t0:.0f}s)")
                except Exception as e: log(f"{year} season {si} tile {futs[fu]} FAILED: {e!r}")
        assert len(paths) >= a.min_tiles, f"only {len(paths)} tiles read for {season}"
        df, n = cell_table(paths, H, W)
        tabs.append(df.add_prefix(f"s{si}_")); npx.append(n.reshape(-1))
        checks.append(dict(season=season, scenes=len(items), tiles=len(pick), tiles_read=len(paths), flags=flags.to_dict()))
    s2 = pd.concat(tabs, axis=1)
    for c in DCOLS: s2[f"d_{c}"] = s2[f"s1_{c}"] - s2[f"s0_{c}"]
    return s2, npx, checks


def s5p_year(s5p_dir, year, H, W):
    """NO2 stack (windows x H x W) for one calendar year, NaN where no retrieval."""
    files = [f for f in sorted(glob.glob(os.path.join(s5p_dir, "s5p_2*.tif"))) if int(os.path.basename(f)[4:8]) == year]
    st = np.full((len(files), H, W), np.nan)
    for k, f in enumerate(files):
        with rasterio.open(f) as s: x = s.read(1).astype(np.float64)[:H, :W]
        st[k] = np.where(np.isfinite(x) & (x > 0), x, np.nan)
    return st


def logmean(st):
    with np.errstate(all="ignore"): m = np.nanmean(st, 0)
    return np.where(m > 0, np.log(np.where(m > 0, m, 1)), np.nan).reshape(-1), np.isfinite(st).sum(0).reshape(-1)


# ----------------------------------------------------------------------------- nets
def fit_edn(X, ygrid, mask, seed, a, n):
    nets = [train_net("edn", X, ygrid, mask, seed * 10 + e, a.epochs, 1, H=X.shape[1], W=X.shape[2])[2] for e in range(n)]
    return nets, float(np.nanmedian(ygrid[mask]))


def pred_members(nets, yc, Xb):
    """Xb: B x C x H x W (or C x H x W). Returns members x B x H x W."""
    import torch
    Xb = Xb[None] if Xb.ndim == 3 else Xb
    with torch.no_grad():
        t = torch.tensor(Xb, dtype=torch.float32)
        return np.stack([net(t).numpy() + yc for net in nets])


# ----------------------------------------------------------------------------- change metrics
def chg_metrics(o, p, ctrl, fit_r2=True):
    from scipy.stats import spearmanr
    A = np.column_stack([np.ones_like(ctrl), ctrl, ctrl ** 2])
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    slope = float(np.polyfit(p, o, 1)[0]) if np.std(p) > 0 else np.nan
    return dict(n=int(len(o)), pearson=float(np.corrcoef(o, p)[0, 1]), spearman=float(spearmanr(o, p)[0]),
                partial_r_given_level=float(np.corrcoef(res(o), res(p))[0, 1]),
                R2=r2(o, p) if fit_r2 else np.nan, slope_obs_on_pred=slope,
                pred_sd_over_obs_sd=float(np.std(p) / np.std(o)))


def main(a):
    os.makedirs(a.out, exist_ok=True); pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    t0 = time.time()
    tdir = os.path.join(a.out, "tiles_c1"); os.makedirs(tdir, exist_ok=True)
    if a.cache_dir:
        hits = glob.glob(os.path.join(a.cache_dir, "**", "c1y*_MGRS-*.npz"), recursive=True)
        for h in hits:
            d = os.path.join(tdir, os.path.basename(h))
            if not os.path.exists(d): shutil.copy(h, d)
        log(f"tile cache: {len(hits)} Collection 1 composites reused")
    feat = pd.read_parquet(a.features)
    tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    s2_all = design_sets(feat)["s2_all"]; local = [c for c in s2_all if not c.startswith(RINGS)]
    ci = {c: i for i, c in enumerate(local)}
    # ------------------------------------------------------------------ 1. Sentinel-2, both years, Collection 1
    s2e, npx_e, checks = build_year(a, tf5, H, W, tdir, a.early)
    s2l, npx_l, checks_l = build_year(a, tf5, H, W, tdir, a.late)
    checks += checks_l
    for t_ in (s2e, s2l):
        miss = [c for c in local if c not in t_.columns]; assert not miss, f"missing columns {miss}"
    valid_e = s2cells & (npx_e[0] > 0.5 * 275 * 275) & (npx_e[1] > 0.1 * 275 * 275)
    valid_l = s2cells & (npx_l[0] > 0.5 * 275 * 275) & (npx_l[1] > 0.1 * 275 * 275)
    Fold = feat[local].values.astype(np.float64)                          # old archive: only fills cells never evaluated
    F23 = s2l[local].values.astype(np.float64)
    F23 = np.where(valid_l[:, None] & np.isfinite(F23), F23, Fold)
    F19 = s2e[local].values.astype(np.float64)
    F19 = np.where(valid_e[:, None] & np.isfinite(F19), F19, F23)
    valid_e = valid_e & valid_l                                            # change is only defined where both years exist
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    log(f"Sentinel-2 coverage in both years: {valid_e.sum()} of {s2cells.sum()} Sentinel-2 cells  ({(time.time() - t0) / 60:.0f} min)")
    # ------------------------------------------------------------------ 2. targets
    stE, stL = s5p_year(a.s5p_dir, a.early, H, W), s5p_year(a.s5p_dir, a.late, H, W)
    yE, nE = logmean(stE); yL, nL = logmean(stL)
    valid = (s2cells & (reg != "sea/other") & (F23[:, ci["s0_frac_water"]] < 0.8) & (nE >= a.min_obs) & (nL >= a.min_obs)
             & np.isfinite(yE) & np.isfinite(yL))
    ev = valid & valid_e
    ybar = np.where(valid, (yE + yL) / 2, np.nan); dobs = yL - yE
    log(f"S5P windows: {a.early} {len(stE)}, {a.late} {len(stL)}; valid land cells {valid.sum()}, evaluated (both years of S2) {ev.sum()}")
    log(f"state-wide median log-NO2 change {a.early}->{a.late}: {np.nanmedian(dobs[ev]):+.3f} "
        f"(removed by the local comparison: meteorology of the year + processor version)")
    # data checks: early vs late land use
    harm_shift = np.nanmedian((F23 - F19)[valid_e & s2cells], 0)
    chk = pd.DataFrame({"feature": local, f"median_{a.early}": np.nanmedian(F19[valid_e], 0), f"median_{a.late}": np.nanmedian(F23[valid_e], 0),
                        "harmonisation_shift": harm_shift})
    key = [f"s{s}_{c}" for s in (0, 1) for c in ("mean_B2", "mean_B4", "mean_B8", "mean_B11", "mean_NDVI", "mean_NDBI", "frac_built", "frac_veg")]
    F19h = np.where(valid_e[:, None], F19 + harm_shift, F23)
    # ------------------------------------------------------------------ rasters
    has = s2cells
    mu = np.nanmean(F23[has], 0); sd = np.nanstd(F23[has], 0) + 1e-6
    Zf = lambda F: np.where(has[:, None], np.nan_to_num((F - mu) / sd), 0.0).astype(np.float32)
    Rf = lambda Z: np.concatenate([Z.T.reshape(len(local), H, W), has.reshape(1, H, W).astype(np.float32)], 0)
    Z23, Z19r, Z19h = Zf(F23), Zf(F19), Zf(F19h)
    Dz = Z23 - Z19r; idx = np.where(valid_e & has)[0]
    perm = np.random.default_rng(11).permutation(idx)
    Z19n = Z23.copy(); Z19n[idx] = Z23[idx] - Dz[perm]                     # NULL: each cell gets another cell's change
    R = {"23": Rf(Z23), "19raw": Rf(Z19r), "19harm": Rf(Z19h), "19null": Rf(Z19n)}
    # LightGBM inputs (rings rebuilt from each year's own table, same recipe as version 12)
    Xl23 = add_context(pd.DataFrame(F23, columns=local), H, W, s2cells.reshape(H, W))[s2_all].values
    Xl19 = add_context(pd.DataFrame(F19, columns=local), H, W, s2cells.reshape(H, W))[s2_all].values
    # ------------------------------------------------------------------ 3. hindcast, 44 km blocks, out-of-fold
    valid2d = valid.reshape(H, W); ygrid = ybar.reshape(H, W)
    fold = block_folds(valid2d, H, W, a.block, 5, 0)
    P = {k: np.full(N, np.nan) for k in ("edn_23", "edn_19raw", "edn_19harm", "edn_19null", "lgbm_23", "lgbm_19raw")}
    for f in range(5):
        te2d = (fold == f) & valid2d; tr2d = valid2d & ~dilate(te2d, 2)
        te, tr = te2d.reshape(-1), tr2d.reshape(-1)
        nets, yc = fit_edn(R["23"], ygrid, tr2d, f, a, a.n_ens)
        for k in ("23", "19raw", "19harm", "19null"):
            P[f"edn_{k}"][te] = pred_members(nets, yc, R[k]).mean(0)[0].reshape(-1)[te]
        m = Model("lgbm_all").fit(Xl23[tr], ybar[tr])
        P["lgbm_23"][te] = m.predict(Xl23[te]); P["lgbm_19raw"][te] = m.predict(Xl19[te])
        log(f"hindcast fold {f + 1}/5 done ({(time.time() - t0) / 60:.0f} min)")
    log(f"level check (out-of-fold R2 of the mean map): EDN {r2(ybar[valid], P['edn_23'][valid]):.3f}, "
        f"LightGBM {r2(ybar[valid], P['lgbm_23'][valid]):.3f}")
    ev2 = ev.reshape(H, W).astype(float)
    loc = lambda d: (np.where(ev, d, 0).reshape(H, W) - boxmean(np.where(ev, d, 0).reshape(H, W), ev2, 9)).reshape(-1)
    dF = F23 - F19
    dbuilt = 0.5 * (dF[:, ci["s0_frac_built"]] + dF[:, ci["s1_frac_built"]])
    dbuilt16 = boxmean(np.where(ev, dbuilt, 0).reshape(H, W), ev2, 1).reshape(-1)
    preds = {"EDN (Collection 1, same processing)": (P["edn_23"] - P["edn_19raw"], True),
             "EDN, median-shift harmonised": (P["edn_23"] - P["edn_19harm"], True),
             "LightGBM (Collection 1)": (P["lgbm_23"] - P["lgbm_19raw"], True),
             "NULL: EDN with land-use change shuffled between cells": (P["edn_23"] - P["edn_19null"], True),
             "model-free: built-up gain in cell": (dbuilt, False),
             "model-free: built-up gain within 16 km": (dbuilt16, False),
             "NO2 level alone (processor-bias check)": (ybar, False)}
    O = loc(dobs)
    # split-half ceiling
    dodd = logmean(stL[0::2])[0] - logmean(stE[0::2])[0]; deven = logmean(stL[1::2])[0] - logmean(stE[1::2])[0]
    okh = ev & np.isfinite(dodd) & np.isfinite(deven)
    lo2 = lambda d: (np.where(okh, d, 0).reshape(H, W) - boxmean(np.where(okh, d, 0).reshape(H, W), okh.reshape(H, W).astype(float), 9)).reshape(-1)
    rh = float(np.corrcoef(lo2(dodd)[okh], lo2(deven)[okh])[0, 1]); rel = 2 * rh / (1 + rh)
    ceiling = float(np.sqrt(max(rel, 0)))
    hind = []
    for scope, sm in {"all evaluated cells": ev, "Tamil Nadu": ev & (reg == "Tamil Nadu"), "Karnataka+Kerala+Andhra": ev & np.isin(reg, NEIGH)}.items():
        for name, (p, fr) in preds.items():
            Lp = loc(p)
            hind.append(dict(scope=scope, predictor=name, **chg_metrics(O[sm], Lp[sm], ybar[sm], fr)))
    hind = pd.DataFrame(hind)
    # growth stratum and named growth areas
    q = np.nanquantile(dbuilt[ev], 0.95); top = ev & (dbuilt >= q); rest = ev & (dbuilt < q)
    Lp = loc(preds["EDN (Collection 1, same processing)"][0])
    se = lambda v: float(np.std(v) / np.sqrt(len(v)))
    strat = pd.DataFrame([dict(group=f"top 5 % built-up gain (>= {q * 100:.1f} pp)", n=int(top.sum()),
                               built_gain_pp=float(np.mean(dbuilt[top]) * 100), obs_local_change_pct=float(np.mean(O[top]) * 100),
                               obs_se=se(O[top]) * 100, pred_local_change_pct=float(np.mean(Lp[top]) * 100)),
                          dict(group="other 95 %", n=int(rest.sum()), built_gain_pp=float(np.mean(dbuilt[rest]) * 100),
                               obs_local_change_pct=float(np.mean(O[rest]) * 100), obs_se=se(O[rest]) * 100,
                               pred_local_change_pct=float(np.mean(Lp[rest]) * 100))])
    areas = []
    for nm, (cx, cy) in SITES.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111)
        for zone, zm in (("core <10 km", d < 10), ("fringe 10-30 km", (d >= 10) & (d < 30))):
            m = ev & zm
            if m.sum() < 3: continue
            areas.append(dict(site=nm, zone=zone, n=int(m.sum()), built_gain_pp=float(np.mean(dbuilt[m]) * 100),
                              obs_local_change_pct=float(np.mean(O[m]) * 100), pred_local_change_pct=float(np.mean(Lp[m]) * 100)))
    areas = pd.DataFrame(areas)
    log(f"hindcast done ({(time.time() - t0) / 60:.0f} min)")
    # ------------------------------------------------------------------ 4. growth scenarios (EDN on all land cells)
    nets, yc = fit_edn(R["23"], ygrid, valid2d, 77, a, a.n_members)
    base = pred_members(nets, yc, R["23"])[:, 0]                           # members x H x W
    tn = valid & (reg == "Tamil Nadu")
    fb, fv = F23[:, ci["s0_frac_built"]], F23[:, ci["s0_frac_veg"]]
    Zu = np.median(Z23[tn & (fb >= np.quantile(fb[tn], 0.98))], 0)          # typical built-up cell
    cand = np.where(tn & (fv > 0.4) & (fb < 0.05))[0]
    cand = np.random.default_rng(3).choice(cand, min(a.n_cells, len(cand)), replace=False)
    rr = np.hypot(*np.meshgrid(np.arange(-H, H), np.arange(-W, W), indexing="ij"))
    single = []
    for al in (0.1, 0.25, 0.5):
        for b0 in range(0, len(cand), 40):
            cb = cand[b0:b0 + 40]
            Xb = np.repeat(R["23"][None], len(cb), 0)
            for j, c in enumerate(cb):
                r_, c_ = divmod(c, W); Xb[j, :len(local), r_, c_] = Z23[c] + al * (Zu - Z23[c])
            pm = pred_members(nets, yc, Xb)                                 # members x B x H x W
            for j, c in enumerate(cb):
                r_, c_ = divmod(c, W)
                dist = rr[H - r_:2 * H - r_, W - c_:2 * W - c_]
                for mi in range(len(nets)):
                    add = np.exp(pm[mi, j]) - np.exp(base[mi])
                    tot = add.sum()
                    single.append(dict(alpha=al, cell=int(c), member=mi, built_frac=float(fb[c]), veg_frac=float(fv[c]),
                                       local_pct=float(100 * (np.exp(pm[mi, j, r_, c_] - base[mi, r_, c_]) - 1)),
                                       share_within_20km=float(add[dist <= 4].sum() / tot) if tot > 0 else np.nan))
        log(f"single-cell scenario alpha {al} done")
    single = pd.DataFrame(single)
    sc = single.groupby(["alpha", "cell"]).agg(local_pct=("local_pct", "mean"), member_sd=("local_pct", "std"),
                                                share20=("share_within_20km", "mean")).reset_index()
    single_sum = sc.groupby("alpha").agg(n=("cell", "size"), median_local_pct=("local_pct", "median"),
                                         p25=("local_pct", lambda v: np.percentile(v, 25)), p75=("local_pct", lambda v: np.percentile(v, 75)),
                                         share_cells_up=("local_pct", lambda v: float((v > 0).mean())),
                                         median_member_sd=("member_sd", "median"), median_share_within_20km=("share20", "median")).reset_index()
    city = []
    for nm, (cx, cy) in SITES.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111)
        ring = has & (d >= 10) & (d < 30) & (fv > 0.3)
        if ring.sum() < 3: continue
        zones = {"core <10 km": valid & (d < 10), "fringe 10-30 km": valid & (d >= 10) & (d < 30), "outer 30-60 km": valid & (d >= 30) & (d < 60)}
        for al in (0.1, 0.25, 0.5):
            Z = Z23.copy(); Z[ring] = Z23[ring] + al * (Zu - Z23[ring])
            pm = pred_members(nets, yc, Rf(Z))[:, 0]
            for zn, zm in zones.items():
                if zm.sum() == 0: continue
                v = [float(100 * np.mean(np.exp(pm[mi].reshape(-1)[zm] - base[mi].reshape(-1)[zm]) - 1)) for mi in range(len(nets))]
                city.append(dict(site=nm, alpha=al, converted_cells=int(ring.sum()), zone=zn, pct_mean=np.mean(v), pct_min=min(v), pct_max=max(v)))
    city = pd.DataFrame(city)
    # 2030 trend projection (growth cells only)
    grow = valid_e & has & (dF[:, ci["s0_frac_built"]] > a.grow_thr) & (dF[:, ci["s1_frac_built"]] > a.grow_thr)
    k = (a.horizon - a.late) / (a.late - a.early)
    Z30 = Z23.copy(); Z30[grow] = Z23[grow] + k * Dz[grow]
    p30 = pred_members(nets, yc, Rf(Z30))[:, 0]
    pc = 100 * (np.exp(p30 - base) - 1)                                     # members x H x W
    pcm = pc.mean(0).reshape(-1); pcsd = pc.std(0).reshape(-1)
    proj = []
    for g, gm in {"Tamil Nadu": valid & (reg == "Tamil Nadu"), **{r_: valid & (reg == r_) for r_ in NEIGH}}.items():
        proj.append(dict(region=g, cells=int(gm.sum()), growth_cells=int((gm & grow).sum()),
                         mean_pct_all_cells=float(pcm[gm].mean()), mean_pct_growth_cells=float(pcm[gm & grow].mean()) if (gm & grow).any() else np.nan,
                         p95_pct=float(np.percentile(pcm[gm], 95)), share_cells_up_gt1pct=float((pcm[gm] > 1).mean())))
    proj = pd.DataFrame(proj)
    sites30 = []
    for nm, (cx, cy) in {**SITES, **{t: v for t, v in TOWNS.items() if t not in SITES}}.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111); m = valid & (d < 15)
        if m.sum(): sites30.append(dict(site=nm, cells=int(m.sum()), growth_cells=int((m & grow).sum()),
                                        pct_2030=float(pcm[m].mean()), member_sd=float(pcsd[m].mean())))
    sites30 = pd.DataFrame(sites30).sort_values("pct_2030", ascending=False)
    topc = np.argsort(-np.where(valid, pcm, -1e9))[:15]
    top30 = pd.DataFrame({"lon": lon[topc].round(3), "lat": lat[topc].round(3), "region": reg[topc],
                          "built_gain_pp_per_yr": (dbuilt[topc] * 100 / (a.late - a.early)).round(2), "pct_2030": pcm[topc].round(2)})
    # ------------------------------------------------------------------ outputs
    chk.to_csv(f"{a.out}/s2_early_vs_late_checks.csv", index=False)
    hind.to_csv(f"{a.out}/hindcast.csv", index=False); strat.to_csv(f"{a.out}/hindcast_growth_stratum.csv", index=False)
    areas.to_csv(f"{a.out}/hindcast_sites.csv", index=False)
    single.to_csv(f"{a.out}/scenario_single_cell_members.csv", index=False); single_sum.to_csv(f"{a.out}/scenario_single_cell.csv", index=False)
    city.to_csv(f"{a.out}/scenario_city_fringe.csv", index=False)
    proj.to_csv(f"{a.out}/projection_{a.horizon}_regions.csv", index=False); sites30.to_csv(f"{a.out}/projection_{a.horizon}_sites.csv", index=False)
    top30.to_csv(f"{a.out}/projection_{a.horizon}_top_cells.csv", index=False)
    np.save(f"{a.out}/projection_{a.horizon}_pct_grid.npy", pcm.reshape(H, W))
    pd.DataFrame({"cell": np.where(ev)[0], "region": reg[ev], "lon": lon[ev], "lat": lat[ev], "ybar": ybar[ev],
                  "obs_change": dobs[ev], "obs_change_local": O[ev], "built_gain": dbuilt[ev], "growth_cell": grow[ev],
                  **{f"pred_{k_}": v[ev] for k_, v in P.items()}, "pct_2030": pcm[ev]}).to_parquet(f"{a.out}/hindcast_cells.parquet")
    s2e[local].assign(npx_s0=npx_e[0], npx_s1=npx_e[1]).to_parquet(f"{a.out}/features_{a.early}_c1_local.parquet")
    s2l[local].assign(npx_s0=npx_l[0], npx_s1=npx_l[1]).to_parquet(f"{a.out}/features_{a.late}_c1_local.parquet")
    json.dump({"args": vars(a), "s2_checks": checks, "split_half_r": rh, "change_reliability": rel, "max_achievable_r": ceiling,
               "growth_threshold_quantile95_pp": float(q * 100), "projection_factor": k, "minutes": (time.time() - t0) / 60},
              open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print(f"\n=== Sentinel-2 {a.early} vs {a.late}: medians over cells with both years ===")
    print(chk[chk.feature.isin(key)].round(4).to_string(index=False))
    gap = max(abs(chk.set_index("feature").loc[f"s{s_}_frac_built"].iloc[0] - chk.set_index("feature").loc[f"s{s_}_frac_built"].iloc[1]) for s_ in (0, 1))
    print(f"consistency: largest change in median built-up fraction = {gap:.3f} -> "
          + ("CONSISTENT (< 0.03)" if gap < 0.03 else "STILL INCONSISTENT: treat the change results as unreliable"))
    print(f"\n=== Hindcast: local NO2 change {a.early}->{a.late}, observed vs predicted (out-of-fold, {a.block * 5.5:.0f} km blocks) ===")
    print(f"split-half reliability of the observed change r = {rh:.3f} -> highest correlation any predictor can reach ~ {ceiling:.2f}")
    print(hind.round(3).to_string(index=False))
    print("\n=== Growth stratum (EDN, Collection 1) ===\n", strat.round(2).to_string(index=False))
    print("\n=== Named sites: built-up gain and local NO2 change ===\n", areas.round(2).to_string(index=False))
    print("\n=== Scenario a: single vegetated cell converted alpha of the way to a typical built-up cell (TN, member mean) ===")
    print(single_sum.round(3).to_string(index=False))
    print("\n=== Scenario b: urban-fringe growth (10-30 km ring) ===\n", city.round(2).to_string(index=False))
    print(f"\n=== Projection {a.horizon} (growth cells continue their {a.early}->{a.late} trend x{k:.2f}); CONDITIONAL on the hindcast ===")
    print(proj.round(2).to_string(index=False)); print(sites30.round(2).to_string(index=False)); print(top30.to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v20")
    ap.add_argument("--early", type=int, default=2019); ap.add_argument("--late", type=int, default=2023)
    ap.add_argument("--horizon", type=int, default=2030)
    ap.add_argument("--max_cloud", type=float, default=20); ap.add_argument("--max_cloud_monsoon", type=float, default=40)
    ap.add_argument("--collection", default="sentinel-2-c1-l2a"); ap.add_argument("--per_tile", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--min_tiles", type=int, default=40)
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--min_obs", type=int, default=15)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=500); ap.add_argument("--n_ens", type=int, default=3)
    ap.add_argument("--n_members", type=int, default=5); ap.add_argument("--n_cells", type=int, default=300)
    ap.add_argument("--grow_thr", type=float, default=0.01)
    main(ap.parse_args())
