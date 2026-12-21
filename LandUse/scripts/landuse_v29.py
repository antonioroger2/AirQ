#!/usr/bin/env python3
"""landuse_v29.py - Kaggle version 29: final growth model, projection scenarios, maps and saved weights.

Version 28 established the model: B_trend3_pm (land cover per year + static Sentinel-2, emission-dispersion network,
level loss + 3 x local-trend loss, power-plant zones out of the change loss). Out-of-fold local-trend r 0.152, gap vs
matched NULL +0.104 beyond plant zones, map R2 0.61, transfer Tamil Nadu -> neighbours +0.177 and back +0.193 over NULL.
Version 29 trains the final ensemble only (16 members on all cells; no cross-validation is repeated) and produces:
  - projection to 2030 under three land-use scenarios for the growth cells (cells with a significant built-area trend):
      trend   : built-area trend continues (as versions 24-28)
      fast    : the trend doubles
      frozen  : land cover stays at 2023 (reference, 0 by construction)
    member spread (5-95 %) per region and site
  - maps (PNG): observed local NO2 trend 2019-2023, built-area trend, learned emission field 2023, projected change
    2030 (trend scenario) and its member spread
  - the 16 trained state dicts (for reuse), grids as .npy
Code reused unchanged from landuse_v28 (data preparation, training, prediction).
"""
import argparse, json, os, sys, time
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
    best = a.final; Xbest, lam = designs[best]
    log(f"final model {best} (lambda {lam}); training {a.n_members} members on all cells")
    if a.weights:
        import glob as _g, torch as _t
        fs = sorted(_g.glob(os.path.join(a.weights, "**", "*member_*.pt"), recursive=True))
        fin = [dict(_t.load(f, map_location="cpu")) for f in fs]; assert len(fin) >= 1, "no weights found"
        assert all(r["design"] == best for r in fin); log(f"loaded {len(fin)} trained members from {a.weights}")
    else:
        fin = None
    jm = dict(base, X=xkey[best], fit_mask="all", lam=lam, mono=0.0, cm=CMK[best], chg=CHG[best], seed=1, tag=("smoke", (-1, -1), 0), epochs=10)
    if fin is None:
        t1 = time.time(); _chunk(([jm], "cuda:0" if torch.cuda.is_available() else "cpu", 4)); log(f"smoke test ok ({time.time() - t1:.1f} s)")
        fin = train_all([dict(base, X=xkey[best], fit_mask="all", lam=lam, mono=0.0, cm=CMK[best], chg=CHG[best], seed=7000 + e, tag=("final", (-1, -1), e)) for e in range(a.n_members)], a)
        tl = pd.DataFrame([{k: v for k, v in r.items() if k != "state"} for r in fin]).drop(columns="tag"); tl.to_csv(f"{a.out}/training_log.csv", index=False)
        log(f"trained; epochs run median {tl.epochs_run.median():.0f}, best epoch median {tl.best_epoch.median():.0f}")
        print(tl.median(numeric_only=True).round(3).to_string())
    tc = tt - tt.mean(); LS = np.stack([L[y] for y in years])
    Lsl = (tc[:, None, None] * (LS - LS.mean(0))).sum(0) / (tc ** 2).sum()
    resd = LS - (LS.mean(0) + tc[:, None, None] * Lsl)
    bse = np.sqrt((resd[:, :, BI] ** 2).sum(0) / (len(years) - 2) / (tc ** 2).sum())
    grow = ev & (Lsl[:, BI] > a.grow_thr) & (Lsl[:, BI] / np.maximum(bse, 1e-9) > 2)
    if a.exclude_growth:
        exg = np.zeros(N, bool); exg[np.load(a.exclude_growth)] = True
        log(f"growth cells {int(grow.sum())}; excluded as unconfirmed {int((grow & exg).sum())}"); grow &= ~exg
    def at(yr):
        X_ = np.clip(LS.mean(0) + (yr - tt.mean()) * Lsl, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    Lnow = at(2023); mk = mkA if best.startswith("A") else mkB
    def at_fast(yr):
        X_ = np.clip(LS.mean(0) + (2023 - tt.mean()) * Lsl + 2 * (yr - 2023) * Lsl, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    Xnow = mk({y: zs(Lnow, Lbar, LCM) for y in years})[:1]; pn = predict_panel(fin, Xnow)[:, 0].reshape(len(fin), N)
    PCS = {}
    for scen, Lf in (("trend", at(a.horizon)), ("fast", at_fast(a.horizon))):
        Lh = np.where(grow[:, None], Lf, Lnow); Xh = mk({y: zs(Lh, Lbar, LCM) for y in years})[:1]
        ph = predict_panel(fin, Xh)[:, 0].reshape(len(fin), N); PCS[scen] = 100 * (np.exp(ph - pn) - 1)
    pc = PCS["trend"]; pcm = pc.mean(0); pcsd = pc.std(0)
    proj = pd.DataFrame([dict(region=g, cells=int(m.sum()), growth_cells=int((m & grow).sum()), mean_pct=float(pcm[m].mean()),
                              mean_pct_growth=float(pcm[m & grow].mean()) if (m & grow).any() else np.nan, p95_pct=float(np.percentile(pcm[m], 95)),
                              member_p05=float(np.percentile(pc[:, m].mean(1), 5)), member_p95=float(np.percentile(pc[:, m].mean(1), 95)),
                              fast_mean_pct=float(PCS["fast"].mean(0)[m].mean()), fast_mean_pct_growth=float(PCS["fast"].mean(0)[m & grow].mean()) if (m & grow).any() else np.nan)
                         for g, m in {"Tamil Nadu": ev & (reg == "Tamil Nadu"), **{r_: ev & (reg == r_) for r_ in NEIGH}}.items() if m.any()])
    sites = []
    for nm, (cx, cy) in {**SITES, **{t_: v for t_, v in TOWNS.items() if t_ not in SITES}}.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111); m = ev & (d < 15)
        if m.sum(): sites.append(dict(site=nm, cells=int(m.sum()), growth_cells=int((m & grow).sum()), built_pp_per_yr=float(Lsl[m, BI].mean() * 100),
                                      pct_to_horizon=float(pcm[m].mean()), member_p05=float(np.percentile(pc[:, m].mean(1), 5)),
                                      member_p95=float(np.percentile(pc[:, m].mean(1), 95)), fast_pct=float(PCS["fast"].mean(0)[m].mean())))
    sites = pd.DataFrame(sites).sort_values("pct_to_horizon", ascending=False)
    # learned kernel reach of the final model
    _, EDN = build_nets(); kr = []
    for r in fin:
        net = EDN(Xbest.shape[1]); net.load_state_dict(r["state"]); k = net.kernel().detach().numpy()
        h = k.shape[0] // 2; yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; rr_ = np.hypot(yy, xx).ravel() * 5.0; w = k.ravel() / k.sum()
        o = np.argsort(rr_); cw = np.cumsum(w[o]); kr.append((rr_[o][np.searchsorted(cw, 0.5)], rr_[o][np.searchsorted(cw, 0.9)]))
    # learned emission field 2023 (members averaged) and in-sample map / trend fit of the ensemble
    import torch
    _, EDN = build_nets(); Em = []; Pall = []
    with torch.no_grad():
        for r in fin:
            net = EDN(Xbest.shape[1]); net.load_state_dict(r["state"]); net.eval()
            Em.append(net.emission(torch.tensor(Xbest[-1:]))[0].numpy())
    Em = np.mean(Em, 0)
    Pin = predict_panel(fin, Xbest).mean(0).reshape(len(years), N); ptr_in = slope(np.stack([loc(Pin[i]) for i in range(len(years))]), tt)
    fit_in = dict(map_R2_in_sample=float(r2(ybar[ev], Pin.mean(0)[ev])), trend_r_in_sample=float(np.corrcoef(obs[ev], ptr_in[ev])[0, 1]))
    # outputs
    os.makedirs(f"{a.out}/weights", exist_ok=True)
    for i, r in enumerate(fin): torch.save({"state": r["state"], "yc": r["yc"], "design": best, "lam": lam}, f"{a.out}/weights/member_{i:02d}.pt")
    proj.to_csv(f"{a.out}/projection_regions.csv", index=False); sites.to_csv(f"{a.out}/projection_sites.csv", index=False)
    G = lambda v: np.where(ev, v, np.nan).reshape(H, W)
    grids = {"obs_local_trend_pct": G(obs * 100), "built_trend_pp": G(Lsl[:, BI] * 100), "emission_2023": np.where(ev2, Em, np.nan),
             "proj_pct_trend": G(pcm), "proj_pct_trend_sd": G(pcsd), "proj_pct_fast": G(PCS["fast"].mean(0)), "growth_cells": G(grow.astype(float))}
    for k_, g_ in grids.items(): np.save(f"{a.out}/grid_{k_}.npy", g_)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        ext = [lon.min(), lon.max(), lat.min(), lat.max()]
        spec = [("obs_local_trend_pct", "Observed local NO$_2$ trend 2019-2023 (%/yr)", "RdBu_r", True),
                ("built_trend_pp", "Built-area trend 2019-2023 (pp/yr)", "magma_r", False),
                ("emission_2023", "Learned emission field 2023 (relative)", "viridis", False),
                ("proj_pct_trend", f"Projected NO$_2$ change to {a.horizon}, trend scenario (%)", "RdBu_r", True),
                ("proj_pct_trend_sd", "Member spread of the projection (pp)", "Greys", False),
                ("proj_pct_fast", f"Projected NO$_2$ change to {a.horizon}, fast-growth scenario (%)", "RdBu_r", True)]
        fig, axs = plt.subplots(2, 3, figsize=(18, 13))
        for ax, (k_, ttl, cmap, sym) in zip(axs.ravel(), spec):
            g_ = grids[k_]; v = np.nanpercentile(np.abs(g_), 98) if sym else None
            im = ax.imshow(g_, extent=ext, cmap=cmap, vmin=-v if sym else np.nanpercentile(g_, 1), vmax=v if sym else np.nanpercentile(g_, 99))
            ax.set_title(ttl, fontsize=11); plt.colorbar(im, ax=ax, shrink=0.7)
            for nm, (cx, cy) in SITES.items(): ax.plot(cx, cy, "k.", ms=3); ax.text(cx + 0.05, cy, nm, fontsize=6)
        fig.tight_layout(); fig.savefig(f"{a.out}/maps.png", dpi=130); plt.close(fig)
        log("maps.png written")
    except Exception as e_:
        log(f"figure failed: {e_!r}")
    json.dump({"args": vars(a), "final": best, "lambda": lam, "kernel_r50_r90_km": np.mean(kr, 0).tolist(), **fit_in,
               "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print(f"\n=== Final model {best}: in-sample fit ===\n{fit_in}")
    print(f"\n=== Projection to {a.horizon} (trend and fast-growth scenarios; member 5-95 %) ===")
    print(proj.round(2).to_string(index=False)); print(sites.round(2).to_string(index=False))
    print(f"learned dispersion kernel: 50 % within {np.mean(kr, 0)[0]:.0f} km, 90 % within {np.mean(kr, 0)[1]:.0f} km")
    os.remove(apath); log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v29"); ap.add_argument("--grids", type=int, default=1); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--horizon", type=int, default=2030); ap.add_argument("--min_obs", type=int, default=15)
    ap.add_argument("--block", type=int, default=8); ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--n_ens", type=int, default=8); ap.add_argument("--n_members", type=int, default=16); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--per_gpu", type=int, default=2); ap.add_argument("--cpu_workers", type=int, default=4)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--grow_thr", type=float, default=0.005)
    ap.add_argument("--plants", default=""); ap.add_argument("--plant_km", type=float, default=30.0)
    ap.add_argument("--s2_optional", action="store_true", help="keep cells lacking a full Sentinel-2 composite (land cover only there)")
    ap.add_argument("--lc_conflict", default="", help=".npy of cells where io-lulc built-up disagrees with ESA WorldCover (v30)")
    ap.add_argument("--final", default="B_trend3_pm")
    ap.add_argument("--weights", default="", help="folder with member_*.pt: load instead of training")
    ap.add_argument("--exclude_growth", default="", help=".npy of cell indices whose growth is not used in the projection")
    main(ap.parse_args())
