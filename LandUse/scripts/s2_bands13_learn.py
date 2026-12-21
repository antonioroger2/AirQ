#!/usr/bin/env python3
"""s2_bands13_learn.py - what do all 13 Sentinel-2 bands together say about NO2, SO2 and CO?
A band value = the land below + whatever the air does to the light. Three questions, every score on HIDDEN AREAS (88 km blocks) in HIDDEN YEARS:
 1 LEVEL    the gas column of that day from the bands: usual look of the land / that day's light / both
 2 CHANGE   only the part that differs from the same cell, month and orbit track in other years: does the light change when the gas changes?
 3 RESPONSE how much each band darkens or brightens per unit of each gas (three gases fitted jointly), set against the known NO2 absorption
Controls: 'wrong day' = bands of the same cell, month and orbit track (same view angle) from another year; 'no blue' = without B1 and B2, where NO2 absorbs; 'angles' = sun angles only.
Extra bands tried for SO2: MODIS 8.6 um emissivity (inside an SO2 band) and the ultraviolet aerosol index (from Sentinel-5P itself, so NOT independent of the labels).
Decision rule fixed before running: the light carries gas information if 'that day' beats 'wrong day' with a 95 % interval above 0;
it is NO2 itself (not haze) only if removing blue also costs skill AND the joint response is negative in B1 and stronger in B1 than in B2."""
import glob, json, sys, time, numpy as np
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
B13 = ["T1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "T9", "T10", "B11", "B12"]; BLUE = {"T1", "B1", "B2"}; GASES = ["NO2", "SO2", "CO"]; YF = {2019: 0, 2023: 0, 2020: 1, 2024: 1, 2021: 2, 2025: 2, 2022: 3}

def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

def other_year_mean(V, cell, month, year, minn=3):
    """mean of V over the same cell and month in OTHER years (nan if fewer than minn days)"""
    k = cell.astype(np.int64) * 12 + month - 1; ky = k * 10 + (year - 2019); u, i = np.unique(k, return_inverse=True); uy, iy = np.unique(ky, return_inverse=True); out = np.empty_like(V, dtype=np.float32)
    for j in range(V.shape[1]):
        v = V[:, j].astype(np.float64); f = np.isfinite(v); w = np.where(f, v, 0)
        n = np.bincount(i, f, len(u))[i] - np.bincount(iy, f, len(uy))[iy]; s = np.bincount(i, w, len(u))[i] - np.bincount(iy, w, len(uy))[iy]; out[:, j] = np.where(n >= minn, s / np.maximum(n, 1), np.nan)
    return out

def wrong_day(cell, month, year, seed=0):
    """for every row, the index of a random row of the same cell and month in a different year (-1 if none)"""
    g = np.random.default_rng(seed); k = cell.astype(np.int64) * 12 + month; o = np.lexsort((g.random(len(k)), k)); ks = k[o]; st = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; en = np.r_[st[1:], len(ks)]; n = np.repeat(en - st, en - st); s = np.repeat(st, en - st); pos = np.arange(len(ks)) - s; out = np.full(len(k), -1)
    for sh in range(1, 25):
        q = s + (pos + sh) % n; c = o[q]; ok = (out[o] < 0) & (year[c] != year[o]) & (sh < n); out[o[ok]] = c[ok]
    return out

def pairs(L): i, j = np.triu_indices(L.shape[1], 1); return L[:, i] - L[:, j]                       # log ratio of every pair of bands

def fit(X, y, seed=0, trees=250):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=trees, learning_rate=.06, num_leaves=63, min_child_samples=200, subsample=.7, subsample_freq=1, colsample_bytree=.4, reg_lambda=5., max_bin=127, random_state=seed, n_jobs=-1, verbose=-1).fit(X, y)

def day_boot(y, pa, pb, day, nb=500, seed=0):
    """95 % interval of R2(a) - R2(b), whole days resampled"""
    u, i = np.unique(day, return_inverse=True); T = ((y - y.mean()) ** 2); D = (y - pb) ** 2 - (y - pa) ** 2; a, b = np.bincount(i, D), np.bincount(i, T); g = np.random.default_rng(seed); J = g.integers(0, len(u), (nb, len(u))); return np.percentile(a[J].sum(1) / b[J].sum(1), [2.5, 97.5])

def response(DL, DG, day, names, nb=300, seed=0):
    """joint least squares of each band's log change on the three gas changes (per robust spread of the gas); days resampled for the interval"""
    u, i = np.unique(day, return_inverse=True); G = np.column_stack([DG, np.ones(len(DG))]); q = G.shape[1]; XX = np.zeros((len(u), q, q)); XY = np.zeros((len(u), q, DL.shape[1]))
    for a in range(q):
        for b in range(q): XX[:, a, b] = np.bincount(i, G[:, a] * G[:, b], len(u))
        for b in range(DL.shape[1]): XY[:, a, b] = np.bincount(i, G[:, a] * DL[:, b], len(u))
    be = np.linalg.solve(XX.sum(0), XY.sum(0)); g = np.random.default_rng(seed); bs = []
    for _ in range(nb): j = g.integers(0, len(u), len(u)); bs.append(np.linalg.solve(XX[j].sum(0), XY[j].sum(0)))
    lo, hi = np.percentile(bs, [2.5, 97.5], 0); return [(GASES[a], names[b], 100 * be[a, b], 100 * lo[a, b], 100 * hi[a, b]) for a in range(3) for b in range(len(names))]

def rings(M, cellgrid, radii=(1, 3, 9)):
    """means of the surroundings (about 16, 38 and 104 km wide)"""
    H, W = cellgrid; out = [M]
    for r in radii:
        k = 2 * r + 1; o = []
        for j in range(M.shape[1]):
            a = M[:, j].reshape(H, W); f = np.isfinite(a).astype(float); s = lambda z: (lambda c: c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k])(np.pad(np.pad(z, r).cumsum(0).cumsum(1), ((1, 0), (1, 0)))); n = s(f); o.append(np.where(n > .5, s(np.nan_to_num(a)) / np.maximum(n, 1), np.nan).ravel())
        out.append(np.array(o).T)
    return np.concatenate(out, 1).astype(np.float32)

def dem(tf, H, W):
    import rasterio, urllib.request, os; os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"); N = H * W; s, n = np.zeros(N), np.zeros(N)
    b = json.dumps({"collections": ["cop-dem-glo-90"], "bbox": [76.2, 8., 80.4, 13.6], "limit": 200}).encode(); F = json.load(urllib.request.urlopen(urllib.request.Request("https://earth-search.aws.element84.com/v1/search", data=b, headers={"Content-Type": "application/json"}), timeout=90))["features"]
    for f in F:
        with rasterio.open(f["assets"]["data"]["href"].replace("s3://", "/vsis3/")) as r: z = r.read(1, out_shape=(240, 240)).astype(float); b = r.bounds
        lo = b.left + (np.arange(240) + .5) * (b.right - b.left) / 240; la = b.top - (np.arange(240) + .5) * (b.top - b.bottom) / 240; xx, yy = np.meshgrid(lo, la); c = np.floor((xx - tf[1]) / tf[0]).astype(int); q = np.floor((yy - tf[3]) / tf[2]).astype(int); ok = (c >= 0) & (c < W) & (q >= 0) & (q < H); k = q[ok] * W + c[ok]; s += np.bincount(k, z[ok], N); n += np.bincount(k, minlength=N)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)

def run(D, out, ntrain=400000, ntest=250000, seed=0, block=16, elev=None, trees=250):
    import pandas as pd
    H, W = D["shape"]; day, cell = D["day"], D["cell"]; year, month = day // 10000, day // 100 % 100; ix = {n: i for i, n in enumerate(D["names"])}; X = D["X"]
    L = np.log(np.maximum(X[:, [ix[b] for b in B13]], 1e-4)); ang = np.column_stack([X[:, ix["sun_el"]], X[:, ix["sun_az"]]]); doy = pd.to_datetime(day.astype(str)).dayofyear.values; sea = np.column_stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)]); ci, ri = cell % W, cell // W; g = np.random.default_rng(seed)
    # fold = hidden blocks x hidden years; two cells around a hidden block are not trained on
    of = g.integers(0, block, 2); bid = ((np.arange(H)[:, None] + of[0]) // block) * 100 + (np.arange(W)[None] + of[1]) // block; ub = np.unique(bid); bf = dict(zip(ub, g.permutation(len(ub)) % 4)); fg = np.vectorize(bf.get)(bid); near = np.zeros((4, H, W), bool)
    for f in range(4):
        m = np.pad(fg == f, 2); near[f] = np.any([np.roll(m, (a, b), (0, 1)) for a in range(-2, 3) for b in range(-2, 3)], 0)[2:-2, 2:-2]
    near = near.reshape(4, -1); fg = fg.ravel(); yf = np.array([YF[y] for y in range(2019, 2026)])[year - 2019]
    orb = np.unique(np.nan_to_num(X[:, ix["orbit"]], nan=-1), return_inverse=True)[1]; co = cell.astype(np.int64) * 100 + orb; ref = other_year_mean(L, co, month, year); DL = L - ref; w = wrong_day(co, month, year); rows, resp, cur = [], [], {}; T9 = {}
    land = {}
    for f in range(4):                                                                                    # usual look of the land, from years outside the hidden ones
        a = yf != f; n = np.bincount(cell[a], minlength=H * W); M = np.stack([np.where(n >= 5, np.bincount(cell[a], L[a, j], H * W) / np.maximum(n, 1), np.nan) for j in range(13)], 1); sd = np.stack([np.where(n >= 5, np.bincount(cell[a], np.nan_to_num(X[a, ix[s]]), H * W) / np.maximum(n, 1), np.nan) for s in D["names"] if s.startswith("sd_")], 1); land[f] = np.concatenate([rings(np.concatenate([M, sd], 1), (H, W)), pairs(M).astype(np.float32)], 1)
    nb = 13 + sum(s.startswith("sd_") for s in D["names"]); noblue = [j for j, b in enumerate(B13) if b not in BLUE]; six = [B13.index(b) for b in ("B2", "B3", "B4", "B8", "B11", "B12")]
    for gas in GASES:
        z = D["gas"][gas].astype(np.float64); z = z * {"NO2": 1e6, "SO2": 1e6, "CO": 1e3}[gas]; ok = np.isfinite(z) & np.isfinite(L).all(1); lo, hi = np.nanpercentile(z[ok], [.1, 99.9]); z = np.clip(z, lo, hi); dz = z - other_year_mean(z[:, None], co, month, year)[:, 0]
        P = {}; te_all = []
        for f in range(4):
            tr = np.flatnonzero(ok & (yf != f) & ~near[f][cell]); te = np.flatnonzero(ok & (yf == f) & (fg[cell] == f) & (w >= 0)); g2 = np.random.default_rng(seed + f); tr = g2.permutation(tr)[:ntrain]; te = np.sort(g2.permutation(te)[:ntest]); te_all.append(te); tw = tr[w[tr] >= 0]
            S = lambda i, l=None, d=None, col=None, geo=False, ex=None: np.concatenate([sea[i]] + ([land[f][cell[i]] if l == "all" else land[f][cell[i]][:, [r * nb + q for r in range(4) for q in six]]] if l else []) + ([(lambda V: np.concatenate([V, pairs(V)], 1))(L[d][:, col if col is not None else list(range(13))]), ang[i if d is i else d]] if d is not None else []) + ([ri[i, None], ci[i, None]] if geo else []) + ([elev[cell[i]][:, None]] if geo and elev is not None else []) + ([D[e][i].reshape(len(i), -1) for e in ex] if ex else []), 1).astype(np.float32)
            V = {"season only": lambda i: S(i), "location + height": lambda i: S(i, geo=True), "land, 6 bands (old)": lambda i: S(i, "six"), "land, 13 bands": lambda i: S(i, "all"), "that day, 13 bands": lambda i: S(i, None, i), "land + that day": lambda i: S(i, "all", i), "land + wrong day": lambda i: S(i, "all", w[i]),
                 "land + that day, no blue": lambda i: S(i, "all", i, noblue), "land + that day + 8.6 um": lambda i: S(i, "all", i, ex=["emis"]), "land + that day + UV index": lambda i: S(i, "all", i, ex=["uv"])}
            for n, F in V.items(): a = tw if "wrong" in n else tr; P.setdefault(("LEVEL", n), []).append(fit(F(a), z[a], seed, trees).predict(F(te)))
            # change: bands and gas relative to the same cell and month in other years
            ok2 = np.isfinite(dz) & np.isfinite(DL).all(1); a = tr[ok2[tr]]; aw = a[(w[a] >= 0)]; aw = aw[ok2[w[aw]]]; b = te; q = lambda V: np.concatenate([V, pairs(V)], 1)
            C = {"angles": lambda i: ang[i], "that day, 13 bands": lambda i: np.c_[q(DL[i]), ang[i]], "wrong day": lambda i: np.c_[q(DL[w[i]]), ang[w[i]]], "that day, no blue": lambda i: np.c_[q(DL[i][:, noblue]), ang[i]], "that day + 8.6 um": lambda i: np.c_[q(DL[i]), ang[i], D["emis_d"][i]], "that day + UV index": lambda i: np.c_[q(DL[i]), ang[i], D["uv"][i]]}
            for n, F in C.items(): k = aw if n == "wrong day" else a; P.setdefault(("CHANGE", n), []).append(fit(F(k).astype(np.float32), dz[k], seed, trees).predict(np.nan_to_num(F(b), nan=np.nan).astype(np.float32)))
            log(gas, "fold", f, "train", len(tr), "test", len(te))
        te = np.concatenate(te_all); P = {k: np.concatenate(v) for k, v in P.items()}
        for (q_, n), p in P.items():
            y = z if q_ == "LEVEL" else dz; m = np.isfinite(y[te]) & (np.isfinite(DL[te]).all(1) if q_ == "CHANGE" else True); t = te[m]; yy, pp = y[t], p[m]; r = dict(gas=gas, test=q_, inputs=n, n=len(t), R2=r2(yy, pp), corr=np.corrcoef(yy, pp)[0, 1])
            if q_ == "LEVEL":                                                                              # the map: mean of all test days per cell
                c = np.bincount(cell[t]); k = np.flatnonzero(c >= 15); r["R2_map"] = r2(np.bincount(cell[t], yy)[k] / c[k], np.bincount(cell[t], pp)[k] / c[k]) if len(k) > 30 else np.nan
            else:                                                                                          # same day, place against place: region-wide weather and haze removed
                u, i = np.unique(day[t], return_inverse=True); c = np.bincount(i); dm = lambda v: v - (np.bincount(i, v) / c)[i]; r["corr_within_day"] = np.corrcoef(dm(yy), dm(pp))[0, 1]
            bn = {"land + that day": "land + wrong day", "land, 13 bands": "land, 6 bands (old)", "that day, 13 bands": "wrong day" if q_ == "CHANGE" else None, "land + that day, no blue": "land + that day", "that day, no blue": "that day, 13 bands", "land + that day + 8.6 um": "land + that day", "that day + 8.6 um": "that day, 13 bands", "land + that day + UV index": "land + that day", "that day + UV index": "that day, 13 bands"}.get(n)
            if bn: pb = P[(q_, bn)][m]; l_, h_ = day_boot(yy, pp, pb, day[t]); r.update(compared_with=bn, gain=r["R2"] - r2(yy, pb), gain_lo=l_, gain_hi=h_)
            rows.append(r)
        T9[gas] = dz; pd.DataFrame(rows).to_csv(f"{out}/bands13_scores.csv", index=False); print(pd.DataFrame(rows).query("gas == @gas").round(4).to_string(index=False), flush=True)
    U = np.column_stack([T9[k] for k in GASES]); m = np.isfinite(U).all(1) & np.isfinite(DL).all(1); sc = np.array([(np.nanpercentile(U[m, j], 84) - np.nanpercentile(U[m, j], 16)) / 2 for j in range(3)]); U = U / sc
    for lab, dmn in (("all variation", False), ("place against place on the same day", True)):
        A, Bm = DL[m].astype(np.float64), U[m]
        if dmn: u, i = np.unique(day[m], return_inverse=True); c = np.bincount(i)[:, None]; dm = lambda V: V - (np.stack([np.bincount(i, V[:, j]) for j in range(V.shape[1])], 1) / c)[i]; A, Bm = dm(A), dm(Bm)
        resp += [dict(variation=lab, gas=a, band=b, pct_per_spread=v, lo=l, hi=h, spread=sc[GASES.index(a)]) for a, b, v, l, h in response(A, Bm, day[m], B13)]
        A2 = A - A[:, [3, 4, 7, 8, 11, 12]] @ np.linalg.lstsq(A[:, [3, 4, 7, 8, 11, 12]], A, rcond=None)[0]                                                     # same, after what red, NIR and SWIR explain
        resp += [dict(variation=lab + ", red/NIR/SWIR removed", gas=a, band=b, pct_per_spread=v, lo=l, hi=h, spread=sc[GASES.index(a)]) for a, b, v, l, h in response(A2[:, :3], Bm, day[m], B13[:3])]
    R = pd.DataFrame(resp); R.to_csv(f"{out}/bands13_response.csv", index=False); R["cell"] = R.apply(lambda q: f"{q.pct_per_spread:+.3f} [{q.lo:+.3f},{q.hi:+.3f}]", axis=1); print(R.pivot_table(index=["variation", "band"], columns="gas", values="cell", aggfunc="first").to_string(), "\nspread of each gas change (umol/m2; CO mmol/m2):", dict(zip(GASES, sc.round(2))), flush=True)
    print("expected NO2 absorption in B1 for that spread, % (0.45 % per 100 umol/m2):", round(-.0045 * sc[0], 3)); return pd.DataFrame(rows), R

def load():
    import datetime as dt
    p = lambda n: np.load(sorted(glob.glob(f"/kaggle/input/**/{n}", recursive=True))[0]); s, gz, m = p("s2_bands13.npz"), p("gas_days.npz"), p("modis_emis.npz"); D = dict(day=s["day"], cell=s["cell"], X=s["X"], names=[str(x) for x in s["names"]], shape=tuple(int(v) for v in s["shape"])); tf = s["tf"]
    ix = {n: i for i, n in enumerate(D["names"])}; k = np.isfinite(D["X"][:, ix["T1"]]) & (D["X"][:, ix["B11"]] > .05); med = np.zeros(D["shape"][0] * D["shape"][1]); nd = (D["X"][:, ix["B3"]] - D["X"][:, ix["B11"]]) / (D["X"][:, ix["B3"]] + D["X"][:, ix["B11"]]); c = np.bincount(D["cell"], minlength=len(med)); med = np.bincount(D["cell"], np.nan_to_num(nd), len(med)) / np.maximum(c, 1); k &= med[D["cell"]] < 0   # sea and lakes out
    # a cell seen by two tiles on one day: keep the clearer one
    o = np.lexsort((-s["frac"], D["cell"], D["day"])); q = D["day"][o].astype(np.int64) * 100000 + D["cell"][o]; keep = np.zeros(len(q), bool); keep[o] = np.r_[True, q[1:] != q[:-1]]; k &= keep
    for n in ("day", "cell", "X"): D[n] = D[n][k]
    di = np.searchsorted(gz["days"], D["day"]); D["gas"] = {n: gz["Z"][di, i, D["cell"]] for i, n in enumerate([str(x) for x in gz["names"]])}; D["uv"] = D["gas"].pop("AI340")[:, None]
    od = lambda a: np.array([dt.date(int(v) // 10000, int(v) // 100 % 100, int(v) % 100).toordinal() for v in a]); u, i = np.unique(D["day"], return_inverse=True); mo = od(m["days"]); j = np.clip(np.searchsorted(mo, od(u), side="right") - 1, 0, None); E = m["E"][j[i], :3, D["cell"]]; E = np.column_stack([E, E[:, 0] - E[:, 1:3].mean(1)]).astype(np.float32); D["emis"] = E; y, mm = D["day"] // 10000, D["day"] // 100 % 100; D["emis_d"] = E - other_year_mean(E, D["cell"], mm, y)
    log("rows", len(D["day"]), "cells", len(np.unique(D["cell"])), "days", len(u), {n: round(float(np.isfinite(v).mean()), 3) for n, v in D["gas"].items()}, "emissivity", round(float(np.isfinite(E[:, 0]).mean()), 3)); return D, tf

def plot(R, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for r, v in enumerate(["all variation", "place against place on the same day"]):
        for c, g in enumerate(GASES):
            q = R[(R.variation == v) & (R.gas == g)].set_index("band").loc[B13]; a = ax[r, c]; a.bar(range(13), q.pct_per_spread, color="#4477aa"); a.errorbar(range(13), q.pct_per_spread, [q.pct_per_spread - q.lo, q.hi - q.pct_per_spread], fmt="none", color="k", capsize=2); a.axhline(0, color="k", lw=.8); a.set_xticks(range(13)); a.set_xticklabels([b.replace("T", "B") for b in B13], fontsize=8); a.set_title(f"{g}: {v}", fontsize=10); a.set_ylabel("band change, % per typical gas swing")
    plt.suptitle("How each Sentinel-2 band changes when a gas is above normal (three gases fitted together, 95 % interval)"); plt.tight_layout(); plt.savefig(f"{out}/bands13_response.png", dpi=110)

if __name__ == "__main__":
    D, tf = load(); e = dem(tf, *D["shape"]); S, R = run(D, "/kaggle/working", elev=e); plot(R, "/kaggle/working"); log("done")
