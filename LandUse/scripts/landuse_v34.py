#!/usr/bin/env python3
"""landuse_v34.py - Kaggle version 34: does the land-use projection forecast REAL future NO2? (2024-2025, never used)

Everything up to version 33 used NO2 of 2019-2023 only. Sentinel-5P NO2 for 2024 and 2025 exists in the dataset and has
never been used by any model. Land cover (io-lulc) ends in 2023, exactly the situation of the 2030 projection. This
version applies the projection method to those two years and checks it against what the satellite observed:
    observed future change  = mean local log NO2 (2024-25) - mean local log NO2 (2022-23)
    network forecast        = the version 31 final ensemble (16 members, trained on 2019-2023 only), fed land cover
                              extrapolated along each cell's 2019-2023 linear trend (as in the projection), same change
    simple forecast         = extrapolated change of built-up area within 16 km (local), slope fitted on 2019-23 only
    NO2 persistence         = each cell's own 2019-2023 local NO2 trend continued (the naive forecast)
Placebo: the same forecasts with the land-cover trends permuted among cells (200 x simple, 30 x network) -> how often
does a random land-use pattern forecast as well? 44 km block bootstrap CIs, paired gaps. CPU only (no training).
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log, boxmean, r2
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within
from landuse_v18 import build_nets
from landuse_v20 import s5p_year, logmean, chg_metrics
from landuse_v21 import CLASSES, NEIGH, SITES, RINGS, io_years, slope
from landuse_v25 import thermal_plants
from landuse_v28 import LCN, BI, train_all, predict_panel, _chunk


def main(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    log(f"GPUs {torch.cuda.device_count()} x {a.per_gpu} processes; epochs {a.epochs}; members {a.n_ens}")
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    years = list(range(2019, 2024)); tt = np.array(years, float)
    lc = io_years(years, tf5, H, W, a, a.out)
    L = {y: lc[y][LCN].values.astype(float) for y in years}; npx = {y: lc[y]["lc_npx"].values for y in years}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in years]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in years])
    st = {y: s5p_year(a.s5p_dir, y, H, W) for y in years}; yl, nn = {}, {}
    for y in years: yl[y], nn[y] = logmean(st[y])
    fw = feat["s0_frac_water"].values; wfrac = np.where(np.isfinite(fw), fw, np.mean([L[y][:, LCN.index("lc_water")] for y in years], 0))
    incl = (s2cells | has_lc) if a.s2_optional else s2cells          # s2_optional: cells without a full Sentinel-2 composite kept (cov channel = 0)
    LCM = (has_lc & (reg != "sea/other")) if a.s2_optional else s2cells
    ev = (incl & has_lc & (reg != "sea/other") & (wfrac < 0.8)
          & np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in years]))
    ev2 = ev.reshape(H, W); idx = np.where(ev)[0]
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LO = np.stack([loc(yl[y]) for y in years]); obs = slope(LO, tt)
    ybar = np.where(ev, np.mean([yl[y] for y in years], 0), np.nan)
    ylev = ybar.reshape(H, W); yloc = np.nan_to_num(LO).reshape(len(years), H, W)
    log(f"evaluated cells {ev.sum()}")
    pl = thermal_plants(a.plants); pl.to_csv(f"{a.out}/thermal_plants.csv", index=False); big = pl[pl.capacity_mw >= 500]
    Dk = np.hypot((lon[:, None] - big.longitude.values[None]) * 108, (lat[:, None] - big.latitude.values[None]) * 111)
    plantz = (Dk < a.plant_km).any(1)
    lcc = np.zeros(N, bool)
    if a.lc_conflict: lcc[np.load(a.lc_conflict)] = True; log(f"land-cover conflict cells (io-lulc vs WorldCover) out of the change loss: {int((ev & lcc).sum())}")
    clean = ev & ~plantz & ~lcc; cm2 = clean.reshape(H, W)
    log(f"thermal plants {len(pl)}, >= 500 MW {len(big)}; evaluated cells in plant zones {int((ev & plantz).sum())} "
        f"(Tamil Nadu {int((ev & plantz & (reg == 'Tamil Nadu')).sum())})")
    # inputs
    Lbar = np.mean([L[y] for y in years], 0)
    S2c = [c for c in design_sets(feat)["s2_all"] if not c.startswith(RINGS)]; S = feat[S2c].values.astype(float)
    def zs(X_, ref, msk=None):
        msk = s2cells if msk is None else msk
        mu = np.nanmean(ref[msk], 0); sd = np.nanstd(ref[msk], 0) + 1e-6
        return np.where(msk[:, None], np.nan_to_num((X_ - mu) / sd), 0.0).astype(np.float32)
    rast = lambda Z: Z.T.reshape(Z.shape[1], H, W)
    ZS = rast(zs(S, S)); cov = s2cells.reshape(1, H, W).astype(np.float32)
    ZL = {y: zs(L[y], Lbar, LCM) for y in years}; ZLbar = zs(Lbar, Lbar, LCM)
    perm = np.random.default_rng(11).permutation(idx); ZLn = {}
    for y in years:
        z = ZLbar.copy(); z[idx] = ZLbar[idx] + (ZL[y] - ZLbar)[perm]; ZLn[y] = z
    mkA = lambda Z: np.stack([np.concatenate([rast(Z[y]), cov], 0) for y in years]).astype(np.float32)
    mkB = lambda Z: np.stack([np.concatenate([rast(Z[y]), ZS, cov], 0) for y in years]).astype(np.float32)
    XA, XB, XBn = mkA(ZL), mkB(ZL), mkB(ZLn)
    designs = {"B_trend_pm": (XB, 10.0), "B_trend3_pm": (XB, 3.0), "NULL_B_trend_pm": (XBn, 10.0), "NULL_B_trend3_pm": (XBn, 3.0)}
    MONO = {}
    CMK = {dn: ("clean" if dn.endswith("_pm") else "evm") for dn in designs}; CHG = {dn: ("trend" if "trend" in dn else "dev") for dn in designs}
    score_X = {dn: (XA if dn.startswith("A") else XB) for dn in designs}                                  # NULLs scored on REAL inputs
    folds = {g: block_folds(ev2, H, W, a.block, 5, g) for g in range(a.grids)}
    trm = {(g, f): ev2 & ~dilate((folds[g] == f) & ev2, 2) for g in range(a.grids) for f in range(5)}
    tn = (reg == "Tamil Nadu").reshape(H, W); nb = np.isin(reg, NEIGH).reshape(H, W)
    trT = ev2 & tn & ~dilate(nb & ev2, 4) & cm2; teT = (ev2 & nb & ~dilate(tn & ev2, 4)).reshape(-1)
    trN = ev2 & nb & ~dilate(tn & ev2, 4); teN = (ev2 & tn & ~dilate(nb & ev2, 4) & cm2).reshape(-1)
    DIRS = {"TN->neighbours": ("trT", teT), "neighbours->TN": ("trN", teN)}
    apath = f"{a.out}/_train_arrays.npz"
    np.savez(apath, XA=XA, XB=XB, XBn=XBn, ylev=ylev, yloc=yloc, evm=ev2, clean=cm2, trT=trT, trN=trN, all=ev2, **{f"fold{g}_{f}": trm[(g, f)] for g in range(a.grids) for f in range(5)})
    xkey = {dn: ("XBn" if dn.startswith("NULL") else "XA" if dn.startswith("A") else "XB") for dn in designs}
    base = dict(arrays=apath, epochs=a.epochs, built_channel=BI)
    import torch
    fs = sorted(glob.glob(os.path.join(a.weights, "**", "*member_*.pt"), recursive=True))
    fin = [dict(torch.load(f, map_location="cpu")) for f in fs]; log(f"loaded {len(fin)} members ({fin[0]['design']}) from {a.weights}")
    best = fin[0]["design"]; mk = mkA if best.startswith("A") else mkB
    fut = [2024, 2025]; base_y = [2022, 2023]
    yf = {}
    for y in fut:
        m_, n_ = logmean(s5p_year(a.s5p_dir, y, H, W)); yf[y] = np.where(n_ >= a.min_obs, m_, np.nan)
    evf = ev & np.logical_and.reduce([np.isfinite(yf[y]) for y in fut])
    def locf(d):
        m = evf & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    obs_f = np.mean([locf(yf[y]) for y in fut], 0) - np.mean([locf(yl[y]) for y in base_y], 0)
    log(f"cells with NO2 in 2024 and 2025: {int(evf.sum())} of {int(ev.sum())}")
    tc = tt - tt.mean(); LS = np.stack([L[y] for y in years])
    Lsl = (tc[:, None, None] * (LS - LS.mean(0))).sum(0) / (tc ** 2).sum()
    def at(yr, sl_):
        X_ = np.clip(LS.mean(0) + (yr - tt.mean()) * sl_, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    def net_fc(sl_):
        ys = base_y + fut
        X_ = np.concatenate([mk({y: zs(at(yr, sl_), Lbar, LCM) for y in years})[:1] for yr in ys], 0)      # (4, C, H, W)
        P = predict_panel(fin, X_).mean(0).reshape(len(ys), N); lp = [locf(P[i]) for i in range(len(ys))]
        return np.mean(lp[2:], 0) - np.mean(lp[:2], 0)
    fc_net = net_fc(Lsl)
    b16 = lambda v: boxmean(np.where(ev, v, 0).reshape(H, W), ev2.astype(float), 1).reshape(-1)
    bslope = Lsl[:, BI]
    coef = np.polyfit(np.nan_to_num(loc(b16(bslope)))[ev] * 100, obs[ev] * 100, 1)[0]                       # fitted on 2019-23 only
    fc_simple = lambda bs: coef * locf(b16(bs)) * (np.mean(fut) - np.mean(base_y))
    fc_s = fc_simple(bslope)
    fc_pers = obs * (np.mean(fut) - np.mean(base_y))
    rng = np.random.default_rng(3); vi = np.where(ev)[0]
    def perm_sl():
        s_ = Lsl.copy(); s_[vi] = Lsl[rng.permutation(vi)]; return s_
    plac_s = [fc_simple(perm_sl()[:, BI]) for _ in range(a.n_perm_simple)]
    plac_n = [net_fc(perm_sl()) for _ in range(a.n_perm_net)]
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block
    rngb = np.random.default_rng(5); cr = lambda o, p: np.corrcoef(o, p)[0, 1]
    scopes = {"all": evf, "Tamil Nadu": evf & (reg == "Tamil Nadu"), "Karnataka+Kerala+Andhra": evf & np.isin(reg, NEIGH),
              "beyond plants & LC conflicts": evf & ~plantz & ~lcc}
    rows, gaps = [], []
    for sc, m in scopes.items():
        ii_ = np.where(m & np.isfinite(obs_f) & np.isfinite(fc_net) & np.isfinite(fc_s))[0]
        grp = [np.where(bid[ii_] == u)[0] for u in np.unique(bid[ii_])]
        BOOT = [np.concatenate([grp[k] for k in rngb.integers(0, len(grp), len(grp))]) for _ in range(a.reps)]
        o = obs_f[ii_]; F = {"network (v31 final)": fc_net[ii_], "simple built-change": fc_s[ii_], "NO2 persistence": fc_pers[ii_]}
        for nm, p in F.items():
            bs = [cr(o[b], p[b]) for b in BOOT]; pl = plac_n if nm.startswith("network") else plac_s if nm.startswith("simple") else None
            pr = [cr(o, q[ii_]) for q in pl] if pl else []
            rows.append(dict(scope=sc, forecast=nm, n=len(ii_), pearson=cr(o, p), spearman=pd.Series(o).corr(pd.Series(p), method="spearman"),
                             r_CI95_lo=np.percentile(bs, 2.5), r_CI95_hi=np.percentile(bs, 97.5), slope_obs_on_pred=np.polyfit(p, o, 1)[0],
                             mean_obs=o.mean(), mean_pred=p.mean(), placebo_r_mean=np.mean(pr) if pr else np.nan,
                             placebo_r_95=np.percentile(pr, 95) if pr else np.nan, placebo_p=float(np.mean(np.array(pr) >= cr(o, p))) if pr else np.nan))
        for x1, x0 in (("network (v31 final)", "NO2 persistence"), ("simple built-change", "NO2 persistence"), ("network (v31 final)", "simple built-change")):
            g = np.array([cr(o[b], F[x1][b]) - cr(o[b], F[x0][b]) for b in BOOT])
            gaps.append(dict(scope=sc, model=x1, minus=x0, gap=cr(o, F[x1]) - cr(o, F[x0]), CI95_lo=np.percentile(g, 2.5), CI95_hi=np.percentile(g, 97.5),
                             p_le_0=float((g <= 0).mean())))
    rows, gaps = pd.DataFrame(rows), pd.DataFrame(gaps)
    # growth-cell view: do cells the projection flags as growing actually rise more?
    tcb = np.sqrt(((LS - (LS.mean(0) + tc[:, None, None] * Lsl))[:, :, BI] ** 2).sum(0) / (len(years) - 2) / (tc ** 2).sum())
    grow = ev & (Lsl[:, BI] > 0.005) & (Lsl[:, BI] / np.maximum(tcb, 1e-9) > 2)
    gv = []
    for sc, m in scopes.items():
        k1, k0 = m & grow & np.isfinite(obs_f), m & ~grow & np.isfinite(obs_f)
        if k1.sum() > 10:
            gv.append(dict(scope=sc, growth_cells=int(k1.sum()), obs_change_growth_pct=100 * obs_f[k1].mean(), obs_change_other_pct=100 * obs_f[k0].mean(),
                           diff_pp=100 * (obs_f[k1].mean() - obs_f[k0].mean()), net_pred_growth_pct=100 * fc_net[k1].mean(), net_pred_other_pct=100 * fc_net[k0].mean()))
    gv = pd.DataFrame(gv)
    rows.to_csv(f"{a.out}/future_skill.csv", index=False); gaps.to_csv(f"{a.out}/future_gaps.csv", index=False); gv.to_csv(f"{a.out}/future_growth_cells.csv", index=False)
    pd.DataFrame({"cell": np.where(evf)[0], "region": reg[evf], "obs_future": obs_f[evf], "fc_net": fc_net[evf], "fc_simple": fc_s[evf],
                  "fc_persistence": fc_pers[evf], "growth": grow[evf]}).to_parquet(f"{a.out}/cells.parquet")
    json.dump({"args": vars(a), "coef_simple": coef, "members": len(fin), "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    if os.path.exists(apath): os.remove(apath)
    print("\n=== REAL future check: local log NO2 change, mean 2024-25 minus mean 2022-23 (no model has seen 2024-25) ===")
    print(rows.round(3).to_string(index=False))
    print("\n=== Paired gaps ===\n" + gaps.round(3).to_string(index=False))
    print("\n=== Growth cells vs other cells, observed and forecast change (%) ===\n" + gv.round(3).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v34"); ap.add_argument("--grids", type=int, default=1); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--min_obs", type=int, default=15); ap.add_argument("--block", type=int, default=8); ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--n_ens", type=int, default=8); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--per_gpu", type=int, default=2); ap.add_argument("--cpu_workers", type=int, default=4)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--plants", default=""); ap.add_argument("--plant_km", type=float, default=30.0)
    ap.add_argument("--lc_conflict", default=""); ap.add_argument("--s2_optional", action="store_true")
    ap.add_argument("--weights", required=True); ap.add_argument("--n_perm_simple", type=int, default=200); ap.add_argument("--n_perm_net", type=int, default=30)
    main(ap.parse_args())
