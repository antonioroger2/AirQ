#!/usr/bin/env python3
"""landuse_v41.py - Kaggle version 41 (CPU): v40 + CHANGING surface reflectance, prediction intervals and a ceiling test.
New inputs: 5-day Sentinel-2 indices 2019-2026 per cell (NDVI, EVI, NDRE, NDMI, NDBI, MNDWI, BSI, NBR, NBR2, albedo), as departures from each cell's
own season (years before the origin year), averaged over 30 days, for the cell, its 25 km surroundings and the whole area.
  S2_lag   the 30 days that ended 30 days before the origin (safe if composites were gap-filled from later scenes)
  S2_now   the last 30 days up to the origin              S2_shuf  the same season one year earlier (control: must not help)
Intervals: 80 % and 95 % ranges from errors on left-out years, scaled by each cell's own variability; coverage checked on the test years.
Ceiling: error left if the area-wide, 100 km or 25 km mean of the future departure were known perfectly (what weather and noise leave over).

landuse_v40.py - Kaggle version 40 (CPU): NO2 forecasts at 5, 15, 30, 60 and 120 days, land use as the base layer.

Two layers, everything known at the forecast origin (no weather, no ERA5):
  1. BASE  = each cell's seasonal climatology (level + 3 harmonics), shrunk towards the climatology that LAND USE predicts
             for it (Sentinel-2 + io-lulc + power-plant exposure; LightGBM, 44 km spatial blocks out of fold, so a cell's
             prior never uses its own history). Empirical Bayes: strength tuned on earlier years only.
  2. STATE = LightGBM on the departure from the base: recent NO2 anomalies of the cell and of its 15/25/100 km surroundings,
             30/90/365-day trailing means, CO and SO2 anomalies, season, plants, land cover and built-up growth.
             Two members, a small linear model and the LightGBM, are weighted by their skill on whole years left out of training
             (all cells share the state-wide anomaly, so a few years are only a few independent samples): members that do not
             generalise in time get weight ~0 and the forecast falls back to the base.
Targets: "window" = the single 5-day map d days ahead; "mean" = the average of the next d days. Log NO2, 5 km and 25 km.
Strictly forward: for origin year Y the climatology uses years < Y, and the state model is trained on origins of 2021..Y-1
whose targets end before Y. Development 2023-24; final 2025-26 (already used by v17 and the baseline study: not pristine).
Models
  clim            per-pixel climatology (v17 reference)          damped    clim + damped last anomaly (the one to beat)
  EB_state        shrunk to the state mean (no land use)         EB_LU     shrunk to the land-use prior
  EB_LUshuf       land use shuffled between cells (control)      EB_geo    shrunk to a location-only prior
  X_noLU          EB_state + state layer without land use        FULL      EB_LU + state layer with land use
  FULL_shuf       FULL with land use shuffled (control)          FULL_noGrowth  FULL without built-up growth
Land-use contribution = FULL vs X_noLU and FULL vs FULL_shuf. Short-history test: base layer with 0 or 1 year of own history.
Known look-ahead: the Sentinel-2 composites are from 2023, so the 2023 development year sees that year's imagery.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DAYS = {5: 1, 15: 3, 30: 6, 60: 12, 120: 24}
PRIORS = ("state", "LU", "LUshuf", "geo"); SCALES = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
QUICK = False
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def gbm(X, y, seed=0, trees=300, leaves=15, leaf=40, col=0.5):
    import lightgbm as lgb
    if QUICK: trees = 8
    return lgb.LGBMRegressor(n_estimators=trees, learning_rate=0.04, num_leaves=leaves, min_child_samples=leaf, subsample=0.7, subsample_freq=1,
                             colsample_bytree=col, reg_lambda=5.0, random_state=seed, n_jobs=os.cpu_count() or 4, verbose=-1).fit(X, y)


LIN = ["cell_0", "cell_30d", "cell_90d", "cell_365d", "box25_0", "box25_30d", "box25_365d", "area_0", "area_30d", "area_365d"]


def ridge(X, y, lam=0.02):
    X = np.nan_to_num(X); n = len(y); s = X.std(0) + 1e-6; Z = X / s
    w = np.linalg.solve(Z.T @ Z / n + lam * np.eye(X.shape[1]), Z.T @ y / n) / s
    return lambda Q: np.nan_to_num(Q) @ w


def weights(M, y):
    """non-negative weights (sum <= 1) of the members, fitted on predictions for left-out years."""
    from scipy.optimize import nnls
    w = nnls(M.T @ M / len(y) + 1e-9 * np.eye(M.shape[1]), np.maximum(M.T @ y / len(y), 0))[0]
    return w / max(1.0, w.sum())


def harm(doy, k=3):
    w = 2 * np.pi * np.asarray(doy, float) / 365.25
    return np.column_stack([np.ones_like(w)] + [f(j * w) for j in range(1, k + 1) for f in (np.sin, np.cos)])


def box(G, r):
    """NaN-aware (2r+1)^2 mean of each map in G (T x H x W)."""
    m = np.isfinite(G).astype(np.float64); k = 2 * r + 1
    def s(a):
        c = np.pad(np.pad(a, ((0, 0), (r, r), (r, r))).cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
        return c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]
    n = s(m); v = s(np.nan_to_num(G).astype(np.float64))
    return np.where(n > 0.5, v / np.maximum(n, 1), np.nan).astype(np.float32)


def trailing(Z, k):
    """mean of the last k rows up to and including each row (NaN-aware)."""
    m = np.isfinite(Z); cs = np.vstack([np.zeros((1, Z.shape[1])), np.nan_to_num(Z).astype(np.float64).cumsum(0)])
    cn = np.vstack([np.zeros((1, Z.shape[1])), m.astype(np.float64).cumsum(0)]); hi = np.arange(1, len(Z) + 1); lo = np.maximum(hi - k, 0)
    n = cn[hi] - cn[lo]
    return np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan).astype(np.float32)


def normal_eq(Y, Hm, rows):
    Yt, Ht = Y[rows], Hm[rows]; W = np.isfinite(Yt).astype(float); Yz = np.nan_to_num(Yt).astype(float)
    A = np.einsum("tk,tn,tl->nkl", Ht, W, Ht, optimize=True); b = np.einsum("tk,tn->nk", Ht, W * Yz, optimize=True)
    return A, b, W.sum(0)


def solve(A, b, lam=None, prior=None):
    K = A.shape[1]
    if lam is None: return np.linalg.solve(A + 1e-3 * np.eye(K), b[..., None])[..., 0]
    return np.linalg.solve(A + np.diag(lam), (b + lam * prior)[..., None])[..., 0]


def oof_prior(X, C, fold, buf, seed):
    """climatology coefficients predicted from features for cells in held-out spatial blocks."""
    P = np.zeros_like(C)
    for f in np.unique(fold):
        tr = ~buf[f]; te = fold == f
        for k in range(C.shape[1]): P[te, k] = gbm(X[tr], C[tr, k], seed + k, trees=200).predict(X[te])
    return P


def run(Y, dates, cellgrid, shape, fold, buf, LUX, geo, lu_dyn, plants, CO, SO, region, a, S2, S2N):
    """Y/CO/SO: windows x cells (log NO2, log CO, scaled SO2). LUX(y): prior features known before year y. lu_dyn(y): dict of state-layer
    land-use features. fold/buf: spatial block id per cell, {fold: bool mask of cells inside or near the fold}."""
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); T, N = Y.shape; H, W = shape
    yr, Hm = dates.year.values, harm(dates.dayofyear.values); rng = np.random.default_rng(1)
    perm = rng.permutation(N); years = [y for y in range(a.first, int(yr.max()) + 1)]
    grid = lambda Z: (lambda G: (G.__setitem__((slice(None), cellgrid), Z), G.reshape(len(Z), H, W))[1])(np.full((len(Z), H * W), np.nan, np.float32))
    # ------------------------------------------------------------------ layer 1: climatologies per origin year (data of years < y only)
    CL, px, hist, cold, SDC = {}, {}, {p: {s: [] for s in SCALES} for p in PRIORS}, [], {}
    for y in years:
        past = np.where(yr < y)[0]; now = np.where(yr == y)[0]; A, b, n = normal_eq(Y, Hm, past); c = solve(A, b); px[y] = Hm @ c.T
        r = Y[past] - px[y][past]; s2 = np.nanmean(r ** 2, 0); s2 = np.where(np.isfinite(s2), s2, np.nanmedian(s2)); s2m = float(np.median(s2)); SDC[y] = np.sqrt(.7 * s2 + .3 * s2m)
        X = LUX(y); Pr = {"state": np.tile(np.median(c, 0), (N, 1)), "LU": oof_prior(X, c, fold, buf, 10), "LUshuf": oof_prior(X[perm], c, fold, buf, 10),
                          "geo": oof_prior(geo, c, fold, buf, 10)}
        CL[y] = {}
        for p in PRIORS:
            tau = ((c - Pr[p]) ** 2).mean(0) + 1e-6; pred = {s: Hm @ solve(A, b, s * s2m / tau, Pr[p]).T for s in SCALES}
            best = min(SCALES, key=lambda s: sum(e for e in hist[p][s])) if hist[p][SCALES[0]] else SCALES[len(SCALES) // 2]           # tuned on earlier years only
            CL[y][p] = pred[best].astype(np.float32)
            for s in SCALES: hist[p][s].append(float(np.nanmean((Y[now] - pred[s][now]) ** 2)))
            # short own history: none, or only the last 12 months before y
            if y >= a.final:
                A1, b1, _ = normal_eq(Y, Hm, np.where(yr == y - 1)[0])
                for lab, q in (("none", Hm @ Pr[p].T), ("1 year", Hm @ solve(A1, b1, best * s2m / tau, Pr[p]).T)):
                    cold.append(dict(year=y, history=lab, model="EB_" + p, sse=((Y[now] - q[now]) ** 2)))
        if y >= a.final: cold.append(dict(year=y, history="1 year", model="clim", sse=(Y[now] - Hm[now] @ solve(A1, b1, np.full(7, .1), np.tile(np.median(c, 0), (N, 1))).T) ** 2))
        log(f"base layer {y}: R2 level prior from land use {1 - ((c[:, 0] - Pr['LU'][:, 0]) ** 2).mean() / c[:, 0].var():.2f}, shuffled {1 - ((c[:, 0] - Pr['LUshuf'][:, 0]) ** 2).mean() / c[:, 0].var():.2f}; ({(time.time() - t0) / 60:.1f} min)")
    # ------------------------------------------------------------------ layer 2: features at each origin, anomalies from that origin year's climatology
    gas = {}
    for y in years:
        past = np.where(yr < y)[0]; keep = np.where((yr == y) | (yr == y - 1))[0]
        for nm, Z in (("co", CO), ("so2", SO)):
            A, b, _ = normal_eq(Z, Hm, past); an = Z[keep] - Hm[keep] @ solve(A, b, np.full(7, 1.0), np.zeros((N, 7))).T
            gas[(y, nm)] = trailing(box(grid(an), 2).reshape(len(keep), -1)[:, cellgrid], 3)[yr[keep] == y]
    def state(y, p):
        keep = np.where((yr == y) | (yr == y - 1))[0]; an = (Y[keep] - CL[y][p][keep]).astype(np.float32); G = grid(an); cur = yr[keep] == y
        bx = {r: box(G, r).reshape(len(keep), -1)[:, cellgrid] for r in (1, 2, 9)}; allm = np.nanmean(an, 1)[:, None]; F = {}
        F["cell_0"] = an; F["cell_1"] = np.vstack([np.full((1, N), np.nan), an[:-1]])
        for k, lab in ((6, "30d"), (18, "90d"), (73, "365d")): F["cell_" + lab] = trailing(an, k)
        for r, km in ((1, 15), (2, 25), (9, 100)): F[f"box{km}_0"] = bx[r]
        for k, lab in ((6, "30d"), (18, "90d"), (73, "365d")): F["box25_" + lab] = trailing(bx[2], k)
        F["box100_30d"] = trailing(bx[9], 6); F["area_0"] = np.repeat(allm, N, 1); F["area_30d"] = np.repeat(trailing(allm, 6), N, 1)
        F["area_365d"] = np.repeat(trailing(allm, 73), N, 1)
        F = {k: v[cur].astype(np.float32) for k, v in F.items()}; F["co"], F["so2"] = gas[(y, "co")], gas[(y, "so2")]
        return F
    def s2state(y):
        """30-day mean departure of each index from the cell's own season; now / lagged 30 days / one year earlier."""
        past = np.where(yr < y)[0]; keep = np.where((yr == y) | (yr == y - 1))[0]; cur = np.where(yr[keep] == y)[0]; D = {"now": {}, "lag": {}, "shuf": {}}
        for j, nm in enumerate(S2N):
            Z = S2[:, j].astype(np.float32); A, b, n = normal_eq(Z, Hm, past); an = (Z[keep] - Hm[keep] @ solve(A, b, np.full(7, 2.0), np.zeros((N, 7))).T).astype(np.float32); an[:, n < 40] = np.nan
            tr30 = trailing(an, 6); bx = trailing(box(grid(an), 2).reshape(len(keep), -1)[:, cellgrid], 6)
            with np.errstate(all="ignore"): ar = np.repeat(np.nanmean(tr30, 1)[:, None], N, 1).astype(np.float32)
            for lab, sh in (("now", 0), ("lag", 6), ("shuf", 73)):
                ix = cur - sh; D[lab].update({f"{nm}_{q}": np.where((ix >= 0)[:, None], W_[np.maximum(ix, 0)], np.nan) for q, W_ in (("cell", tr30), ("25km", bx), ("area", ar))})
        return D
    S2S = {y: s2state(y) for y in years}
    ST = {(y, p): state(y, p) for y in years for p in ("state", "LU", "LUshuf")}; log(f"origin features built ({(time.time() - t0) / 60:.1f} min)")
    ORI = {y: np.where(yr == y)[0] for y in years}; DYN = {y: lu_dyn(y) for y in years}
    VAR = {"X_noLU": ("state", None, ()), "FULL": ("LU", "real", ()), "FULL_shuf": ("LUshuf", "perm", ()), "S2_lag": ("LU", "real", ()),
           "S2_now": ("LU", "real", ()), "S2_shuf": ("LU", "real", ())}
    def tw(o, k, kind): return [o + k] if kind == "window" else list(range(o + 1, o + k + 1))
    def feats(y, v, oi, ci, k, kind):
        p, mode, drop = VAR[v]; F = ST[(y, p)]; o = ORI[y][oi]; mid = o + (k if kind == "window" else (k + 1) // 2); hmid = harm_ext(mid)
        dy = S2S[y][v[3:]] if v.startswith("S2_") else {}
        cols = [F[n][oi, ci] for n in F] + [dy[n][oi, ci] for n in dy] + [hmid[:, 1], hmid[:, 2], CLm(y, p, o, ci, k, kind)]
        if mode: cols += [plants[ci, j] for j in range(plants.shape[1])] if mode == "real" else [plants[perm[ci], j] for j in range(plants.shape[1])]
        if mode: cols += [d[ci] if mode == "real" else d[perm[ci]] for n, d in DYN[y].items() if n not in drop]
        return np.column_stack(cols).astype(np.float32)
    step = float(np.median(np.diff(dates.values).astype("timedelta64[D]").astype(float)))
    doy_ext = np.concatenate([dates.dayofyear.values, (dates[-1] + pd.to_timedelta(np.arange(1, 26) * step, "D")).dayofyear.values])
    HX = harm(doy_ext); harm_ext = lambda t: HX[t]
    CX = {(y, p): np.vstack([CL[y][p], np.repeat(CL[y][p][-1:], 25, 0)]) for y in years for p in PRIORS}
    for y in years:                                                                                       # climatology beyond the last observed window
        for p in PRIORS:
            coef = np.linalg.lstsq(Hm, CL[y][p], rcond=None)[0]; CX[(y, p)][T:] = HX[T:] @ coef
    pxX = {y: np.vstack([px[y], HX[T:] @ np.linalg.lstsq(Hm, px[y], rcond=None)[0]]) for y in years}
    def avg(Z, o, ci, k, kind):
        if kind == "window": return Z[o + k, ci]
        return np.mean([Z[o + j, ci] for j in range(1, k + 1)], 0)
    def CLm(y, p, o, ci, k, kind): return avg(CX[(y, p)], o, ci, k, kind)
    def obs(o, ci, k, kind):
        if kind == "window": return Y[o + k, ci]
        V = np.stack([Y[o + j, ci] for j in range(1, k + 1)]); n = np.isfinite(V).sum(0)
        return np.where(n >= max(1, k / 3), np.nansum(V, 0) / np.maximum(n, 1), np.nan)
    blk = (cellgrid // W // 5) * 1000 + cellgrid % W // 5; _, blk = np.unique(blk, return_inverse=True); nb = blk.max() + 1
    sb = (cellgrid // W // 8) * 1000 + cellgrid % W // 8; _, sb = np.unique(sb, return_inverse=True)
    MON = np.concatenate([dates.month.values, (dates[-1] + pd.to_timedelta(np.arange(1, 26) * step, "D")).month.values]); wet = lambda m: (m >= 6) & (m <= 11)
    SHOW = ("FULL", "S2_lag", "S2_now"); IV, CE = [], []; bid = lambda e, r: box(grid(e[None].astype(np.float32)), r).reshape(-1)[cellgrid]
    E, latest, WT = [], {}, []; NAMES = ["clim", "damped"] + ["EB_" + p for p in PRIORS] + list(VAR)
    for d, k in DAYS.items():
        for kind in (("window",) if d == 5 else ("window", "mean")):
            for y in [q for q in years if q >= a.dev]:
                start = np.where(yr == y)[0][0]; R = []
                for q in range(a.first, y):                                                              # training origins: targets end before year y
                    oi = np.where(ORI[q] + k < start)[0]
                    if len(oi): R.append((q, oi))
                nper = a.rows // len(R); tr = {}; QU = {}; ph = [0.0, 0.0]; Ms = {}
                for q, oi in R:
                    i, c_ = rng.choice(oi, nper), rng.integers(0, N, nper); t = obs(ORI[q][i], c_, k, kind); m = np.isfinite(t); tr[q] = (i[m], c_[m], t[m])
                    an0 = Y[ORI[q][i[m]], c_[m]] - px[q][ORI[q][i[m]], c_[m]]; res = t[m] - avg(pxX[q], ORI[q][i[m]], c_[m], k, kind); g = np.isfinite(an0)
                    ph[0] += (an0[g] * res[g]).sum(); ph[1] += (an0[g] ** 2).sum()
                for v, (p, _, _) in VAR.items():
                    Xt = np.vstack([feats(q, v, i, c_, k, kind) for q, (i, c_, _) in tr.items()])
                    yt = np.concatenate([t - CLm(q, p, ORI[q][i], c_, k, kind) for q, (i, c_, t) in tr.items()])
                    names = list(ST[(y, p)]); li = [names.index(n) for n in LIN] + ([len(names) + j for j in range(3 * len(S2N))] if v.startswith("S2_") else []); gy = np.concatenate([np.full(len(t), q) for q, (_, _, t) in tr.items()])
                    fit = lambda m: (ridge(Xt[m][:, li].astype(float), yt[m]), gbm(Xt[m], yt[m], 3, trees=a.trees, leaves=15, leaf=300, col=0.6))
                    uq = np.unique(gy); fo_ = np.searchsorted(uq, gy) % 3; oot = np.zeros((len(yt), 2)); wt = np.zeros(2)
                    if len(uq) > 1:
                        for f in np.unique(fo_):
                            l_, g_ = fit(fo_ != f); oot[fo_ == f] = np.column_stack([l_(Xt[fo_ == f][:, li].astype(float)), g_.predict(Xt[fo_ == f])])
                        wt = weights(oot, yt)
                    if len(uq) > 1 and v in SHOW:                                            # interval widths from left-out-year errors, by monsoon / dry target season
                        cc = np.concatenate([c_ for _, (_, c_, _) in tr.items()]); mo = np.concatenate([MON[np.minimum(ORI[q][i] + k, len(MON) - 1)] for q, (i, _, _) in tr.items()])
                        z = (yt - oot @ wt) / SDC[y][cc]; QU[v] = {w: np.percentile(z[wet(mo) == w], [2.5, 10, 90, 97.5]) for w in (True, False)}
                    Ms[v] = (li, *fit(np.ones(len(yt), bool)), wt); WT.append(dict(days=d, target=kind, year=y, model=v, w_linear=wt[0], w_gbm=wt[1]))
                phi = ph[0] / max(ph[1], 1e-9); allc = np.arange(N)
                for i, o in enumerate(ORI[y]):
                    done = o + k < T
                    if not done and not (o == T - 1): continue
                    oo = np.full(N, o); ii = np.full(N, i); P = {"clim": avg(pxX[y], oo, allc, k, kind)}
                    P["damped"] = P["clim"] + phi * np.nan_to_num(Y[o] - px[y][o])
                    for p in PRIORS: P["EB_" + p] = CLm(y, p, oo, allc, k, kind)
                    for v, (p, _, _) in VAR.items(): Q = feats(y, v, ii, allc, k, kind); li, l_, g_, wt = Ms[v]; P[v] = P["EB_" + p] + wt[0] * l_(Q[:, li].astype(float)) + wt[1] * g_.predict(Q)
                    if o == T - 1: latest[(d, kind)] = {v: (P[v], P[v] - P["EB_LU"], *(P[v] + q * SDC[y] for q in QU[v][bool(wet(MON[o + k]))])) for v in SHOW}
                    if not done: continue
                    t = obs(oo, allc, k, kind); ok = np.isfinite(t)
                    if ok.sum() < 200: continue
                    for v in SHOW:
                        q = QU[v][bool(wet(MON[o + k]))]; lo2, lo1, hi1, hi2 = (P[v] + x * SDC[y] for x in q); IV.append(dict(days=d, target=kind, year=y, model=v, n=int(ok.sum()),
                            in80=int(((t >= lo1) & (t <= hi1))[ok].sum()), in95=int(((t >= lo2) & (t <= hi2))[ok].sum()), width80=float((hi1 - lo1)[ok].sum())))
                    e = np.where(ok, t - P["FULL"], np.nan); CE.append(dict(days=d, target=kind, year=y, n=int(ok.sum()), st=float(t[ok].sum()), stt=float((t[ok].astype(float) ** 2).sum()), model=float(np.nansum(e ** 2)),
                        area_known=float(np.nansum((e - np.nanmean(e)) ** 2)), km100_known=float(np.nansum((e - bid(e, 9)) ** 2)), km25_known=float(np.nansum((e - bid(e, 2)) ** 2))))
                    cnt = np.bincount(blk[ok], minlength=nb); g25 = cnt >= 8; am = lambda x: np.bincount(blk[ok], x[ok], nb)[g25] / cnt[g25]
                    E.append(dict(days=d, kind=kind, year=y, o=o, scale="5 km", ok=ok, t=t[ok].astype(np.float32), P={m: P[m][ok].astype(np.float32) for m in NAMES}))
                    E.append(dict(days=d, kind=kind, year=y, o=o, scale="25 km", ok=None, t=am(t).astype(np.float32), P={m: am(P[m]).astype(np.float32) for m in NAMES}))
            log(f"{d} d {kind} done ({(time.time() - t0) / 60:.1f} min)")
    iv = pd.DataFrame(IV); iv["period"] = np.where(iv.year >= a.final, "final 2025-26", "dev 2023-24"); iv = iv.groupby(["period", "days", "target", "model"])[["n", "in80", "in95", "width80"]].sum()
    pd.DataFrame({"cover80": iv.in80 / iv.n, "cover95": iv.in95 / iv.n, "width80_pct": 100 * (np.exp(iv.width80 / iv.n) - 1)}).reset_index().to_csv(f"{a.out}/intervals.csv", index=False)
    ce = pd.DataFrame(CE); ce["period"] = np.where(ce.year >= a.final, "final 2025-26", "dev 2023-24"); ce = ce.drop(columns="year").groupby(["period", "days", "target"]).sum(); sst = ce.stt - ce.st ** 2 / ce.n
    pd.DataFrame({q: 1 - ce[q] / sst for q in ("model", "area_known", "km100_known", "km25_known")}).reset_index().to_csv(f"{a.out}/ceiling_R2.csv", index=False)
    pd.DataFrame(WT).to_csv(f"{a.out}/state_layer_weights.csv", index=False)
    return score(E, NAMES, region, sb, cold, latest, cellgrid, a)


def score(E, NAMES, region, sb, cold, latest, cellgrid, a):
    rng = np.random.default_rng(7); sk, gp = [], []
    PAIR = [("FULL", "damped"), ("FULL", "X_noLU"), ("FULL", "FULL_shuf"), ("S2_lag", "FULL"), ("S2_now", "FULL"), ("S2_shuf", "FULL"), ("S2_lag", "damped"), ("S2_now", "damped"), ("EB_LU", "EB_state"), ("EB_LU", "EB_LUshuf"), ("EB_LU", "EB_geo"),
            ("X_noLU", "damped")]
    REG = {"all": None, "Tamil Nadu": region == "Tamil Nadu", "Karnataka+Kerala+Andhra": np.isin(region, ["Karnataka", "Kerala", "Andhra Pradesh"])}
    keys = sorted({(e["days"], e["kind"]) for e in E})
    for per, inper in (("dev 2023-24", lambda y: y < a.final), ("final 2025-26", lambda y: y >= a.final)):
        for d, kind in keys:
            for scale in ("5 km", "25 km"):
                S = [e for e in E if e["days"] == d and e["kind"] == kind and e["scale"] == scale and inper(e["year"])]
                if not S: continue
                for rg, m in REG.items():
                    if scale == "25 km" and m is not None: continue
                    sel = [np.ones(len(e["t"]), bool) if m is None else m[e["ok"]] for e in S]; n = np.array([s.sum() for s in sel], float)
                    st = np.array([e["t"][s].sum() for e, s in zip(S, sel)], float); mu = st.sum() / n.sum()
                    sst = np.array([((e["t"][s] - mu) ** 2).sum() for e, s in zip(S, sel)], float)
                    sse = {q: np.array([((e["t"][s] - e["P"][q][s]) ** 2).sum() for e, s in zip(S, sel)], float) for q in NAMES}
                    for q in NAMES:
                        sk.append(dict(period=per, days=d, target=kind, scale=scale, region=rg, model=q, windows=len(S), R2=1 - sse[q].sum() / sst.sum(),
                                       skill_vs_clim=1 - sse[q].sum() / sse["clim"].sum(), median_abs_pct=100 * np.median(np.concatenate([np.abs(np.exp(e["P"][q][s] - e["t"][s]) - 1) for e, s in zip(S, sel)]))))
                    L = max(6, DAYS[d]); nw = len(S); nbk = int(np.ceil(nw / L)); B = [np.concatenate([np.arange(s, s + L) % nw for s in rng.integers(0, nw, nbk)])[:nw] for _ in range(a.reps)]
                    for q1, q0 in PAIR:
                        g = np.array([1 - sse[q1][b].sum() / sse[q0][b].sum() for b in B]); row = dict(period=per, days=d, target=kind, scale=scale, region=rg, model=q1, minus=q0,
                            mse_cut_pct=100 * (1 - sse[q1].sum() / sse[q0].sum()), lo=100 * np.percentile(g, 2.5), hi=100 * np.percentile(g, 97.5), p_time=float((g <= 0).mean()))
                        if scale == "5 km" and m is None:                                                 # second CI: resample 44 km spatial blocks
                            K = sb.max() + 1; q_ = {q: sum(np.bincount(sb[e["ok"]], (e["t"] - e["P"][q]) ** 2, K) for e in S) for q in (q1, q0)}; R = rng.integers(0, K, (a.reps, K))
                            gs = 1 - q_[q1][R].sum(1) / q_[q0][R].sum(1); row.update(p_space=float((gs <= 0).mean()))
                        gp.append(row)
    sk, gp = pd.DataFrame(sk), pd.DataFrame(gp); cs = []
    for h in ("none", "1 year"):
        for q in sorted({c["model"] for c in cold if c["history"] == h}):
            cs.append(dict(own_history=h, model=q, mse=float(np.nansum([np.nansum(c["sse"]) for c in cold if c["model"] == q and c["history"] == h])
                                                             / np.sum([np.isfinite(c["sse"]).sum() for c in cold if c["model"] == q and c["history"] == h]))))
    cs = pd.DataFrame(cs)
    if len(cs): cs["mse_cut_vs_EB_state_pct"] = [100 * (1 - r.mse / cs[(cs.own_history == r.own_history) & (cs.model == "EB_state")].mse.iloc[0]) for r in cs.itertuples()]
    sk.to_csv(f"{a.out}/forecast_skill.csv", index=False); gp.to_csv(f"{a.out}/forecast_gaps.csv", index=False); cs.to_csv(f"{a.out}/short_history.csv", index=False)
    return sk, gp, cs, latest


def main(a):
    import rasterio
    from landuse_v12 import s5p_grid, dilate, block_folds
    from landuse_v15 import design_sets
    from landuse_v16 import regions_within
    from landuse_v21 import CLASSES, io_years
    from landuse_v25 import thermal_plants
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); os.makedirs(a.out, exist_ok=True)
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N0 = H * W; r_, c_ = np.mgrid[:H, :W]
    lon = (tf5.c + (c_ + .5) * tf5.a).reshape(-1); lat = (tf5.f + (r_ + .5) * tf5.e).reshape(-1); reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    files = sorted(glob.glob(os.path.join(a.s5p_dir, "s5p_2*.tif"))); dates = pd.DatetimeIndex(pd.to_datetime([os.path.basename(f)[4:12] for f in files], format="%Y%m%d"))
    R = np.full((3, len(files), N0), np.nan, np.float32)
    for t, f in enumerate(files):
        with rasterio.open(f) as s: R[:, t] = s.read([1, 2, 3])[:, :H, :W].reshape(3, -1)
    log(f"{len(dates)} windows {dates[0].date()}..{dates[-1].date()}, steps {sorted(set(np.diff(dates.values).astype('timedelta64[D]').astype(int)))}")
    lcy = list(range(2017, 2024)); lc = io_years(lcy, tf5, H, W, a, a.out); LCN = [f"lc_{n}" for n in CLASSES.values()]; BI = LCN.index("lc_built")
    L = {y: lc[y][LCN].values.astype(float) for y in lcy}; npx = {y: lc[y]["lc_npx"].values for y in lcy}; full = np.median(np.concatenate([v[v > 0] for v in npx.values()]))
    fw = feat["s0_frac_water"].values; wf = np.where(np.isfinite(fw), fw, np.mean([L[y][:, LCN.index("lc_water")] for y in lcy], 0))
    n0 = (np.isfinite(R[0]) & (R[0] > 0))[dates.year < a.first].sum(0)
    keep = np.logical_and.reduce([npx[y] > .5 * full for y in lcy]) & (reg != "sea/other") & (wf < .8) & (n0 >= a.min_obs); cells = np.where(keep)[0]; log(f"{len(cells)} cells")
    lg = lambda X: np.where(np.isfinite(X) & (X > 0), np.log(np.where(X > 0, X, 1)), np.nan).astype(np.float32)
    Y, CO = lg(R[0][:, cells]), lg(R[1][:, cells]); SO = np.where(np.isfinite(R[2][:, cells]), R[2][:, cells], np.nan); SO = (SO / np.nanstd(SO[dates.year < a.first])).astype(np.float32)
    z = np.load(sorted(glob.glob(os.path.join(a.cache_dir, "**", "s2_dynamic.npz"), recursive=True))[0]); assert list(z["dates"]) == [q.strftime("%Y%m%d") for q in dates], "S2 and S5P windows differ"
    S2N = ["NDVI", "NDRE", "NDMI", "NDBI", "MNDWI", "BSI", "NBR", "NBR2", "ALBEDO"]; nm_ = list(z["names"]); S2D = z["X"][:, [nm_.index(q) for q in S2N]][:, :, cells].astype(np.float32); log(f"S2 5-day indices {S2D.shape}, present {np.isfinite(S2D[:, 0]).mean():.2f}")
    fo = block_folds(keep.reshape(H, W), H, W, a.block, 5, 0); buf = {f: dilate((fo == f) & keep.reshape(H, W), 2).reshape(-1)[cells] for f in range(5)}; fold = fo.reshape(-1)[cells]
    pl = thermal_plants(a.plants); D = np.hypot((lon[cells, None] - pl.longitude.values) * 108, (lat[cells, None] - pl.latitude.values) * 111)
    PS = np.column_stack([np.log1p((pl.capacity_mw.values * np.exp(-D / s)).sum(1)) for s in (10, 25, 50)])
    lcc = np.zeros(N0, bool)
    if a.lc_conflict: lcc[np.load(a.lc_conflict)] = True
    S2 = feat[design_sets(feat)["s2_all"]].values[cells]; kg = keep.reshape(1, H, W)
    around = lambda v, r: box(np.where(kg, v.reshape(1, H, W), np.nan).astype(np.float32), r).reshape(-1)[cells]
    def lcfeat(y):
        z = min(y - 1, 2023); Lz = L[z]; ys = [q for q in lcy if q <= z]; tq = np.array(ys, float) - np.mean(ys)
        rate = (tq[:, None] * np.stack([L[q][:, BI] for q in ys])).sum(0) / (tq ** 2).sum(); rate = np.where(lcc, 0, rate) * 100                    # built-up pp per year
        F = {n: Lz[cells, i] for i, n in enumerate(LCN)}; F["built15"] = around(Lz[:, BI], 1); F["built45"] = around(Lz[:, BI], 4)
        F["growth_cell"] = rate[cells]; F["growth15"] = around(rate, 1); return F
    a.growth_names = ("growth_cell", "growth15")
    LUX = lambda y: np.column_stack([S2, PS] + [v for n, v in lcfeat(y).items() if n not in a.growth_names]).astype(np.float32)
    sk, gp, cs, latest = run(Y, dates, cells, (H, W), fold, buf, LUX, np.column_stack([lon[cells], lat[cells]]), lcfeat, PS, CO, SO, reg[cells], a, S2D, S2N)
    out = pd.DataFrame({"cell": cells, "lon": lon[cells], "lat": lat[cells], "region": reg[cells]}); U = 1e6
    for (d, kind), M in latest.items():
        for m, (F, dev, l95, l80, h80, h95) in M.items():
            tag = f"{m}_{kind}_{d}d"; out[f"no2_umol_{tag}"] = U * np.exp(F); out[f"vs_normal_pct_{tag}"] = 100 * (np.exp(dev) - 1)
            for q, x in (("lo95", l95), ("lo80", l80), ("hi80", h80), ("hi95", h95)): out[f"{q}_{tag}"] = U * np.exp(x)
    out.to_parquet(f"{a.out}/latest_forecast.parquet"); json.dump({"args": vars(a), "origin": str(dates[-1].date())}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 5, figsize=(24, 12)); ext = [lon.min(), lon.max(), lat.min(), lat.max()]
        for j, d in enumerate(DAYS):
            kd = "window" if d == 5 else "mean"
            for i, (col, cm) in enumerate(((f"no2_umol_FULL_{kd}_{d}d", "inferno"), (f"vs_normal_pct_FULL_{kd}_{d}d", "RdBu_r"))):
                g = np.full(N0, np.nan); g[cells] = out[col]; v = np.nanpercentile(np.abs(g), 98); im = ax[i, j].imshow(g.reshape(H, W), cmap=cm, vmin=-v if i else np.nanpercentile(g, 2), vmax=v, extent=ext)
                ax[i, j].set_title((f"NO$_2$, mean of next {d} days (µmol/m²)" if i == 0 else f"change from normal, next {d} days (%)"), fontsize=10); fig.colorbar(im, ax=ax[i, j], shrink=.6)
        fig.suptitle(f"Forecast from {dates[-1].date()}"); fig.tight_layout(); fig.savefig(f"{a.out}/latest_forecast.png", dpi=100)
    except Exception as e: log(f"map failed: {e}")
    for per in sk.period.unique():
        q = sk[(sk.period == per) & (sk.region == "all")]
        for met in ("R2", "skill_vs_clim"): print(f"\n=== {per}, {met} ===\n" + q.pivot_table(index=["scale", "target", "model"], columns="days", values=met, sort=False).round(3).to_string())
    print("\n=== MSE cut (%) of model vs reference; p_time = 30+ day block bootstrap, p_space = 44 km block bootstrap ===\n" + gp.round(3).to_string(index=False))
    for nm in ("intervals", "ceiling_R2"): print(f"\n=== {nm} ===\n" + pd.read_csv(f"{a.out}/{nm}.csv").round(3).to_string(index=False))
    print("\n=== State-layer weights (0 = the member did not generalise to left-out years) ===\n" + pd.read_csv(f"{a.out}/state_layer_weights.csv").query("model in ['FULL', 'X_noLU']").round(2).to_string(index=False))
    print("\n=== Base layer with little own history, 2025-26 ===\n" + cs.round(4).to_string(index=False)); log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for r in ("s5p_dir", "features", "land_cells"): ap.add_argument("--" + r, required=r != "land_cells")
    ap.add_argument("--out", default="/kaggle/working/landuse_v41"); ap.add_argument("--cache_dir", default="/kaggle/input"); ap.add_argument("--plants", default="")
    ap.add_argument("--lc_conflict", default=""); ap.add_argument("--min_obs", type=int, default=40); ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--first", type=int, default=2021); ap.add_argument("--dev", type=int, default=2023); ap.add_argument("--final", type=int, default=2025)
    ap.add_argument("--rows", type=int, default=240000); ap.add_argument("--trees", type=int, default=150); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="smoke run on real data: 8 trees, two leads, few rows; scores are meaningless")
    a_ = ap.parse_args()
    if a_.quick: QUICK = True; DAYS = {5: 1, 120: 24}; a_.rows, a_.reps = 20000, 50
    main(a_)
