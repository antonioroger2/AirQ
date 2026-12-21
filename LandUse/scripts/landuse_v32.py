#!/usr/bin/env python3
"""landuse_v32.py - Kaggle version 32: FORWARD-IN-TIME test of the growth network (train on early years, predict later change).

Versions 24-31 validated the growth network across space (44 km blocks, other states) but trained and scored on the same
years. Version 32 holds out TIME as well: the network is trained on land cover and NO2 of 2019-2021 only (targets: level
and local trend / yearly deviations of those years), then given the land cover of 2022-2023 - which it has never seen,
with NO2 it has never seen - and asked how local NO2 moved:
    forward change = mean local log NO2 (2022-23) - mean local log NO2 (2019-21), observed vs predicted.
Two settings: (1) held-out years only (fit on all cells), (2) held-out years AND held-out 44 km blocks (strictest).
Designs: B_trend3_pm (final v29 design) and B_l3_pm (yearly-deviation target), each with a matched NULL (land-cover
changes swapped between cells). Power-plant zones and land-cover conflict cells (v30/v31) out of the change loss.
Benchmarks: the NO2 past local trend 2019-21 extrapolated (does land use add beyond NO2's own history?), and the raw
built-area change within 16 km. Partial r of the network given past trend and NO2 level. 44 km block bootstrap.
No NO2 of any test year, weather, coordinates or calendar is an input.
"""
import argparse, itertools, json, os, sys, time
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


def pcor(y, x, Z):
    Z = np.column_stack([np.ones(len(y)), Z]); ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    return float(np.corrcoef(ry, rx)[0, 1])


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
    ev = (s2cells & has_lc & (reg != "sea/other") & (feat["s0_frac_water"].values < 0.8)
          & np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in years]))
    ev2 = ev.reshape(H, W); idx = np.where(ev)[0]
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LO = np.stack([loc(yl[y]) for y in years]); obs = slope(LO, tt)
    ybar = np.where(ev, np.mean([yl[y] for y in years], 0), np.nan)
    ylev = ybar.reshape(H, W); yloc = np.nan_to_num(LO).reshape(len(years), H, W)
    ytr = [i for i, y in enumerate(years) if y in a.train_years]; yte = [i for i, y in enumerate(years) if y not in a.train_years]
    assert len(ytr) >= 3 and len(yte) >= 1 and max(ytr) < min(yte), "training years must precede the test years"
    ylev_tr = np.where(ev, np.mean([yl[years[i]] for i in ytr], 0), np.nan).reshape(H, W); yloc_tr = yloc[ytr]     # targets: TRAIN years only
    log(f"train years {[years[i] for i in ytr]}, test years {[years[i] for i in yte]}")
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
    def zs(X_, ref):
        mu = np.nanmean(ref[s2cells], 0); sd = np.nanstd(ref[s2cells], 0) + 1e-6
        return np.where(s2cells[:, None], np.nan_to_num((X_ - mu) / sd), 0.0).astype(np.float32)
    rast = lambda Z: Z.T.reshape(Z.shape[1], H, W)
    ZS = rast(zs(S, S)); cov = s2cells.reshape(1, H, W).astype(np.float32)
    ZL = {y: zs(L[y], Lbar) for y in years}; ZLbar = zs(Lbar, Lbar)
    perm = np.random.default_rng(11).permutation(idx); ZLn = {}
    for y in years:
        z = ZLbar.copy(); z[idx] = ZLbar[idx] + (ZL[y] - ZLbar)[perm]; ZLn[y] = z
    mkA = lambda Z: np.stack([np.concatenate([rast(Z[y]), cov], 0) for y in years]).astype(np.float32)
    mkB = lambda Z: np.stack([np.concatenate([rast(Z[y]), ZS, cov], 0) for y in years]).astype(np.float32)
    XA, XB, XBn = mkA(ZL), mkB(ZL), mkB(ZLn)
    designs = {"B_trend3_pm": (XB, 3.0), "B_l3_pm": (XB, 3.0), "NULL_B_trend3_pm": (XBn, 3.0), "NULL_B_l3_pm": (XBn, 3.0)}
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
    np.savez(apath, XA=XA[ytr], XB=XB[ytr], XBn=XBn[ytr], ylev=ylev_tr, yloc=yloc_tr, evm=ev2, clean=cm2, trT=trT, trN=trN, all=ev2, **{f"fold{g}_{f}": trm[(g, f)] for g in range(a.grids) for f in range(5)})
    xkey = {dn: ("XBn" if dn.startswith("NULL") else "XA" if dn.startswith("A") else "XB") for dn in designs}
    base = dict(arrays=apath, epochs=a.epochs, built_channel=BI)
    jobs = []
    for di, (dn, (X_, lam)) in enumerate(designs.items()):
        jobs += [dict(base, X=xkey[dn], fit_mask=f"fold{g}_{f}", lam=lam, mono=0.0, cm=CMK[dn], chg=CHG[dn], seed=100000 * g + 1000 * di + 10 * f + e, tag=(dn, (g, f), e))
                 for g in range(a.grids) for f in range(5) for e in range(a.n_ens)]
        jobs += [dict(base, X=xkey[dn], fit_mask="all", lam=lam, mono=0.0, cm=CMK[dn], chg=CHG[dn], seed=7000 + 100 * di + e, tag=(dn, "all", e)) for e in range(2 * a.n_ens)]
    jm = next(j for j in jobs if j["chg"] == "trend")
    t1 = time.time(); sm_ = _chunk(([dict(jobs[0], epochs=10), dict(jm, epochs=10)], "cuda:0" if torch.cuda.is_available() else "cpu", 4))[1]
    log(f"smoke test ok: 10 epochs in {time.time() - t1:.1f} s")
    log(f"training {len(jobs)} networks on {len(ytr)} years")
    res = train_all(jobs, a)
    tl = pd.DataFrame([{k: v for k, v in r.items() if k != "state"} for r in res])
    tl["design"] = [t[0] for t in tl.tag]; tl["setting"] = ["years only" if t[1] == "all" else "years + blocks" for t in tl.tag]; tl = tl.drop(columns="tag")
    tl.to_csv(f"{a.out}/training_log.csv", index=False)
    log(f"networks trained ({(time.time() - t0) / 60:.0f} min); epochs run median {tl.epochs_run.median():.0f}, best epoch median {tl.best_epoch.median():.0f}")
    print(tl.groupby(["design", "setting"])[["epochs_run", "best_epoch", "train_level", "train_change", "val_level", "val_change", "minutes"]].median().round(3).to_string())
    score_X = {dn: (XA if dn.startswith("A") else XB) for dn in designs}                  # all 5 years, REAL land cover
    P = {}
    for dn in designs:
        pa = predict_panel([r for r, j in zip(res, jobs) if j["tag"][0] == dn and j["tag"][1] == "all"], score_X[dn]).mean(0).reshape(len(years), N)
        pb = np.zeros((len(years), N))
        for g in range(a.grids):
            for f in range(5):
                rr = [r for r, j in zip(res, jobs) if j["tag"][0] == dn and j["tag"][1] == (g, f)]
                pf = predict_panel(rr, score_X[dn]).mean(0).reshape(len(years), N); te = (folds[g] == f).reshape(-1) & ev
                pb[:, te] += pf[:, te] / a.grids
        P[(dn, "years only")] = pa; P[(dn, "years + blocks")] = pb
    fwd = lambda Lc: Lc[yte].mean(0) - Lc[ytr].mean(0)
    fobs = fwd(LO)
    fpred = {k: fwd(np.stack([loc(v[i]) for i in range(len(years))])) for k, v in P.items()}
    past = slope(LO[ytr], tt[ytr]) * (np.mean(tt[yte]) - np.mean(tt[ytr]))                   # NO2's own past trend, extrapolated
    Bt = np.stack([L[y][:, BI] for y in years]); db = fwd(Bt)
    b16 = loc(boxmean(np.where(ev, db, 0).reshape(H, W), ev2.astype(float), 1).reshape(-1))
    lvl = np.mean([yl[years[i]] for i in ytr], 0)
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block
    rngb = np.random.default_rng(5); cr = lambda o, p: np.corrcoef(o, p)[0, 1]
    scopes = {"all": ev, "Tamil Nadu": ev & (reg == "Tamil Nadu"), "Karnataka+Kerala+Andhra": ev & np.isin(reg, NEIGH),
              "beyond plants & LC conflicts": ev & ~plantz & ~lcc}
    rows, gaps = [], []
    for sc, m in scopes.items():
        ii_ = np.where(m)[0]; grp = [np.where(bid[ii_] == u)[0] for u in np.unique(bid[ii_])]
        BOOT = [np.concatenate([grp[k] for k in rngb.integers(0, len(grp), len(grp))]) for _ in range(a.reps)]
        o = fobs[ii_]
        preds = {f"{dn} [{st}]": fpred[(dn, st)][ii_] for (dn, st) in fpred}
        preds["benchmark: NO2 past trend extrapolated"] = past[ii_]; preds["benchmark: built change within 16 km"] = b16[ii_]
        for nm, p in preds.items():
            bs = [cr(o[b], p[b]) for b in BOOT]
            rows.append(dict(scope=sc, predictor=nm, n=len(ii_), pearson=cr(o, p), spearman=pd.Series(o).corr(pd.Series(p), method="spearman"),
                             r_CI95_lo=np.percentile(bs, 2.5), r_CI95_hi=np.percentile(bs, 97.5), slope_obs_on_pred=np.polyfit(p, o, 1)[0],
                             partial_r_given_past_and_level=pcor(o, p, np.column_stack([past[ii_], lvl[ii_]]))))
        for st in ("years only", "years + blocks"):
            for dn, ref in (("B_trend3_pm", "NULL_B_trend3_pm"), ("B_l3_pm", "NULL_B_l3_pm")):
                p1, p0 = fpred[(dn, st)][ii_], fpred[(ref, st)][ii_]
                g = np.array([cr(o[b], p1[b]) - cr(o[b], p0[b]) for b in BOOT])
                gaps.append(dict(scope=sc, setting=st, model=dn, minus=ref, gap=cr(o, p1) - cr(o, p0), CI95_lo=np.percentile(g, 2.5),
                                 CI95_hi=np.percentile(g, 97.5), p_le_0=float((g <= 0).mean())))
    rows, gaps = pd.DataFrame(rows), pd.DataFrame(gaps)
    rows.to_csv(f"{a.out}/forward_skill.csv", index=False); gaps.to_csv(f"{a.out}/forward_gaps.csv", index=False)
    pd.DataFrame({"cell": idx, "region": reg[ev], "obs_forward": fobs[ev], "past_trend": past[ev], "built16": b16[ev],
                  **{f"pred_{dn}_{st.replace(' ', '')}": v[ev] for (dn, st), v in fpred.items()}}).to_parquet(f"{a.out}/cells.parquet")
    json.dump({"args": vars(a), "train_years": [years[i] for i in ytr], "test_years": [years[i] for i in yte], "minutes": (time.time() - t0) / 60},
              open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    os.remove(apath)
    print(f"\n=== Forward change of local log NO2: mean {[years[i] for i in yte]} minus mean {[years[i] for i in ytr]}, observed vs predicted ===")
    print(rows.round(3).to_string(index=False))
    print("\n=== Paired block-bootstrap gaps vs matched NULL ===\n" + gaps.round(3).to_string(index=False))
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v32"); ap.add_argument("--grids", type=int, default=2); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--min_obs", type=int, default=15); ap.add_argument("--block", type=int, default=8); ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--n_ens", type=int, default=8); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--per_gpu", type=int, default=2); ap.add_argument("--cpu_workers", type=int, default=4)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--plants", default=""); ap.add_argument("--plant_km", type=float, default=30.0)
    ap.add_argument("--lc_conflict", default="")
    ap.add_argument("--train_years", type=lambda s: [int(x) for x in s.split(",")], default=[2019, 2020, 2021])
    main(ap.parse_args())
