#!/usr/bin/env python3
"""landuse_v2.py - pure land-use pollution signatures from native-resolution Sentinel-2 surface reflectance.

Rule: learn pollution signatures from land use (Sentinel-2 surface reflectance), not from temporal or climatic
patterns. No gas history, no climatology, no calendar, no weather in the model inputs.

Step 1  features : Sentinel-2 L2A from Earth Search (AWS, public COGs, no login), read at 20 m, cloud-masked with
                   SCL, median composite per MGRS tile for a season. Every 20 m pixel is assigned to its
                   Sentinel-5P grid cell and per-cell statistics are accumulated (means, NDVI/NDBI percentiles,
                   land-cover fractions, edge density, texture). Context rings of ~16, 27 and 50 km are added.
Step 2  target   : long-term mean Sentinel-5P column per cell (2019-2023), log scale for NO2 and CO.
Step 3  test     : spatial block K-fold (blocks of ~20, 40, 80 km, buffer ring removed from training) and
                   leave-one-city-out. Baselines: mean, geography (kNN on lat/lon). Headline numbers:
                   S2-only vs geography, and S2+geography minus geography (what land use adds).
"""
import argparse, glob, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio
from rasterio.enums import Resampling
from pyproj import Transformer

TN_BBOX = (76.2, 8.0, 80.4, 13.6)
ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22", "scl"]
GOOD_SCL = (4, 5, 6, 7)                   # vegetation, bare soil, water, unclassified
HB = 64                                   # histogram bins on [-1, 1] for index percentiles
CITIES = {"Chennai": (80.27, 13.08), "Coimbatore": (76.96, 11.02), "Madurai": (78.12, 9.93),
          "Tiruchirappalli": (78.70, 10.80), "Salem": (78.15, 11.66), "Thoothukudi": (78.13, 8.76),
          "Hosur": (77.83, 12.74), "Neyveli": (79.48, 11.60), "Mettur": (77.80, 11.79)}


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- grid + target
def s5p_grid(s5p_dir):
    ref = sorted(glob.glob(os.path.join(s5p_dir, "s5p_2*.tif")))[0]
    with rasterio.open(ref) as s: return s.transform, s.height, s.width


def s5p_target(s5p_dir, y0, y1, H, W):
    files = [f for f in sorted(glob.glob(os.path.join(s5p_dir, "s5p_2*.tif")))
             if y0 <= int(os.path.basename(f)[4:8]) <= y1]
    sm = np.zeros((3, H, W)); n = np.zeros((3, H, W))
    for f in files:
        with rasterio.open(f) as s: x = s.read().astype(np.float64)[:3, :H, :W]
        ok = np.isfinite(x) & (x > -1e3)
        ok[:2] &= x[:2] > 0                # NO2 / CO: zero = no retrieval in this export
        sm += np.where(ok, x, 0); n += ok
    log(f"target: {len(files)} windows {y0}-{y1}")
    return sm / np.maximum(n, 1), n


# ----------------------------------------------------------------------------- Sentinel-2 at 20 m
def search(season, max_cloud, per_tile):
    from pystac_client import Client
    cat = Client.open("https://earth-search.aws.element84.com/v1")
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=TN_BBOX, datetime=season,
                            query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=5000).items())
    tiles = {}
    for it in items: tiles.setdefault(it.properties.get("grid:code") or it.properties.get("s2:mgrs_tile"), []).append(it)
    pick = {t: sorted(v, key=lambda i: i.properties["eo:cloud_cover"])[:per_tile] for t, v in tiles.items()}
    log(f"Earth Search {season}: {len(items)} scenes, {len(pick)} tiles, using up to {per_tile} per tile")
    return pick


def read20(href, shape):
    for k in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
                with rasterio.open(href) as s:
                    return s.read(1, out_shape=shape, resampling=Resampling.average), s.transform, s.crs, s.width
        except Exception as e:
            if k == 3: raise
            time.sleep(3 * (k + 1))


def tile_features(tile, items, tf5, H, W, out_dir):
    """median 20 m composite of one MGRS tile, accumulated onto the S5P cell grid; cached per tile."""
    path = os.path.join(out_dir, f"{tile}.npz")
    if os.path.exists(path): return path
    shape = (5490, 5490)
    masks, tfm, crs = [], None, None
    for it in items:
        scl, tfm, crs, _ = read20(it.assets["scl"].href, shape)
        masks.append(np.isin(scl, GOOD_SCL)); del scl
    b = {}
    for a in ASSETS[:-1]:                                     # one band at a time keeps memory near 1 GB per tile
        st = np.full((len(items),) + shape, np.nan, np.float32)
        for k, it in enumerate(items):
            x, _, _, _ = read20(it.assets[a].href, shape)
            rb = (it.assets[a].extra_fields.get("raster:bands") or [{}])[0]
            sc = rb.get("scale", 1e-4)
            off = 0.0 if it.properties.get("earthsearch:boa_offset_applied") else rb.get("offset", 0.0)   # Earth Search already removed the -0.1 offset
            np.copyto(st[k], x.astype(np.float32) * sc + off, where=masks[k] & (x > 0)); del x
        with np.errstate(all="ignore"): b[a] = np.nanmedian(st, 0) if len(items) > 1 else st[0]
        del st
    del masks
    valid = np.isfinite(b["red"]) & np.isfinite(b["swir16"])
    # 20 m pixel centres -> lon/lat -> S5P cell
    rows, cols = np.nonzero(valid)
    xs = tfm.c + (cols + 0.5) * tfm.a; ys = tfm.f + (rows + 0.5) * tfm.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    ci = np.floor((lon - tf5.c) / tf5.a).astype(int); ri = np.floor((lat - tf5.f) / tf5.e).astype(int)
    inn = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
    rows, cols, cell = rows[inn], cols[inn], ri[inn] * W + ci[inn]
    v = lambda a: b[a][rows, cols]
    nd = lambda x, y: np.clip((x - y) / (x + y + 1e-6), -1, 1)
    B2, B3, B4, B8, B11, B12 = v("blue"), v("green"), v("red"), v("nir"), v("swir16"), v("swir22")
    ndvi, ndbi, mndwi = nd(B8, B4), nd(B11, B8), nd(B3, B11)
    bsi = nd(B11 + B4, B8 + B2)
    built = (ndbi > 0) & (ndvi < 0.2); veg = ndvi > 0.4; water = mndwi > 0.2; bare = (bsi > 0.1) & (ndvi < 0.2) & ~built
    # edge density of built-up (built pixel with a non-built 4-neighbour), on the full 20 m raster
    bm = np.zeros(shape, bool); bm[rows, cols] = built
    edge = bm & ~(np.roll(bm, 1, 0) & np.roll(bm, -1, 0) & np.roll(bm, 1, 1) & np.roll(bm, -1, 1))
    edge = edge[rows, cols]
    cont = np.stack([B2, B3, B4, B8, B11, B12, ndvi, ndbi, mndwi, bsi])
    N = H * W
    cnt = np.bincount(cell, minlength=N).astype(np.float64)
    s1 = np.stack([np.bincount(cell, c, N) for c in cont]); s2 = np.stack([np.bincount(cell, c * c, N) for c in cont])
    fr = np.stack([np.bincount(cell, m.astype(float), N) for m in (built, veg, water, bare, edge)])
    hb = lambda x: np.clip(((x + 1) / 2 * HB).astype(int), 0, HB - 1)
    hist = np.stack([np.bincount(cell * HB + hb(x), minlength=N * HB).reshape(N, HB) for x in (ndvi, ndbi)])
    np.savez_compressed(path, cnt=cnt, s1=s1, s2=s2, fr=fr, hist=hist)
    return path


CONT = ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDBI", "MNDWI", "BSI"]


def cell_table(paths, H, W):
    acc = None
    for p in paths:
        d = dict(np.load(p))
        acc = d if acc is None else {k: acc[k] + d[k] for k in d}
    n = acc["cnt"]; m = np.maximum(n, 1)
    F = {}
    for i, c in enumerate(CONT):
        mu = acc["s1"][i] / m; F[f"mean_{c}"] = mu; F[f"std_{c}"] = np.sqrt(np.maximum(acc["s2"][i] / m - mu ** 2, 0))
    for i, c in enumerate(["built", "veg", "water", "bare", "edge"]): F[f"frac_{c}"] = acc["fr"][i] / m
    cen = (np.arange(HB) + 0.5) / HB * 2 - 1
    for j, nm in enumerate(["NDVI", "NDBI"]):
        cdf = np.cumsum(acc["hist"][j], 1) / np.maximum(acc["hist"][j].sum(1, keepdims=True), 1)
        for q in (10, 50, 90): F[f"p{q}_{nm}"] = cen[np.clip((cdf < q / 100).sum(1), 0, HB - 1)]
    df = pd.DataFrame({k: v.reshape(-1) for k, v in F.items()})
    df["coverage"] = np.minimum(n.reshape(-1) / (275 * 275), 1.0)   # 20 m px per ~5.5 km cell (overlapping tiles counted twice)
    return df, n.reshape(H, W)


def add_context(df, H, W, valid, radii=(1, 3, 5, 9)):
    base = [c for c in df.columns if c != "coverage"]
    w = valid.astype(float)
    def boxmean(a, r):
        k = 2 * r + 1; pa = np.pad(a * w, r); pw = np.pad(w, r)
        ca = pa.cumsum(0).cumsum(1); cw = pw.cumsum(0).cumsum(1)
        ca = np.pad(ca, ((1, 0), (1, 0))); cw = np.pad(cw, ((1, 0), (1, 0)))
        S = lambda c: c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
        return S(ca) / np.maximum(S(cw), 1e-9)
    out = {c: df[c].values for c in df.columns}
    for r in radii:
        for c in base:
            out[f"r{r}_{c}"] = boxmean(np.nan_to_num(df[c].values.reshape(H, W)), r).reshape(-1)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- evaluation
def metrics(y, p):
    from scipy.stats import spearmanr
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    top = y >= np.quantile(y, 0.9); ptop = p >= np.quantile(p, 0.9)
    return dict(R2=float(r2), pearson=float(np.corrcoef(y, p)[0, 1]), spearman=float(spearmanr(y, p)[0]),
                top10_precision=float((top & ptop).sum() / max(ptop.sum(), 1)))


def fit_predict(name, Xtr, ytr, Xte, seed=0):
    if name == "mean": return np.full(len(Xte), ytr.mean())
    if name == "geo_knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(10, weights="distance").fit(Xtr, ytr).predict(Xte)
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, random_state=seed, verbose=-1)
    return m.fit(Xtr, ytr).predict(Xte)


def dilate(m, r):
    out = m.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1): out |= np.roll(np.roll(m, di, 0), dj, 1)
    return out


def run_cv(designs, y, valid, H, W, block, folds=5, buffer=2, seed=0):
    rng = np.random.default_rng(seed)
    bi, bj = np.arange(H)[:, None] // block, np.arange(W)[None, :] // block
    bid = (bi * 1000 + bj)
    ub = np.unique(bid[valid]); assign = dict(zip(ub, rng.permutation(len(ub)) % folds))
    fold = np.vectorize(lambda b: assign.get(b, -1))(bid)
    vi = np.where(valid.reshape(-1))[0]
    preds = {k: np.full(len(vi), np.nan) for k in designs}
    for f in range(folds):
        te = fold.reshape(-1)[vi] == f
        tr = ~dilate((fold == f) & valid, buffer).reshape(-1)[vi]
        for k, X in designs.items(): preds[k][te] = fit_predict(k.split(":")[0], X[tr], y[tr], X[te], seed)
    return preds


def main(a):
    os.makedirs(a.out, exist_ok=True); tdir = os.path.join(a.out, "tiles"); os.makedirs(tdir, exist_ok=True)
    tf5, H, W = s5p_grid(a.s5p_dir)
    log(f"S5P grid {H}x{W}, cell {tf5.a:.4f} deg")
    # ---- step 1: features
    pick = search(a.season, a.max_cloud, a.per_tile)
    if a.max_tiles: pick = dict(list(pick.items())[:a.max_tiles])
    paths, t0 = [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(tile_features, t, it, tf5, H, W, tdir): t for t, it in pick.items()}
        for k, fu in enumerate(futs):
            try: paths.append(fu.result()); log(f"tile {futs[fu]} done ({k + 1}/{len(futs)}, {time.time() - t0:.0f}s)")
            except Exception as e: log(f"tile {futs[fu]} FAILED: {e!r}")
    assert paths, "no Sentinel-2 tile succeeded"
    df, npx = cell_table(paths, H, W)
    # ---- step 2: target
    tgt, nobs = s5p_target(a.s5p_dir, a.y0, a.y1, H, W)
    rows, cols = np.mgrid[:H, :W]
    lon = tf5.c + (cols + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    land = (npx > 0.5 * 275 * 275)
    df = add_context(df, H, W, land)
    df.insert(0, "lat", lat.reshape(-1)); df.insert(0, "lon", lon.reshape(-1))
    df.to_parquet(os.path.join(a.out, "cell_features.parquet"))
    s2cols = [c for c in df.columns if c not in ("lon", "lat")]
    log(f"features: {len(s2cols)} per cell; land cells with >=50% S2 coverage: {land.sum()}")
    rows_out = []
    for p_i, gas in enumerate(["NO2", "CO", "SO2"]):
        valid = land & (nobs[p_i] >= a.min_obs)
        y = tgt[p_i][valid]
        if gas in ("NO2", "CO"): y = np.log(y)
        Xs2, Xgeo = df[s2cols].values[valid.reshape(-1)], df[["lon", "lat"]].values[valid.reshape(-1)]
        designs = {"mean": Xgeo, "geo_knn": Xgeo, "lgbm_s2": Xs2, "lgbm_s2_geo": np.hstack([Xs2, Xgeo])}
        for block in a.blocks:
            P = run_cv(designs, y, valid, H, W, block)
            for k, p in P.items():
                m = metrics(y, p); m.update(gas=gas, block_cells=block, block_km=round(block * 5.5), model=k, n=len(y)); rows_out.append(m)
            r = {k: metrics(y, p)["R2"] for k, p in P.items()}
            log(f"{gas} block {block} (~{block * 5.5:.0f} km): S2-only {r['lgbm_s2']:.3f} | geography {r['geo_knn']:.3f} | "
                f"S2+geo {r['lgbm_s2_geo']:.3f} | land use adds over geography {r['lgbm_s2_geo'] - r['geo_knn']:+.3f}")
        # leave-one-city-out (30 km disc held out, 2-cell buffer)
        for city, (cx, cy) in CITIES.items():
            d = np.hypot((lon - cx) * 108, (lat - cy) * 111)
            te_m = (d < 30) & valid
            if te_m.sum() < 5: continue
            tr_m = valid & ~dilate(te_m, 2)
            vi = valid.reshape(-1)
            te = te_m.reshape(-1)[vi]; tr = tr_m.reshape(-1)[vi]
            for k in ("geo_knn", "lgbm_s2"):
                X = designs[k]; p = fit_predict(k, X[tr], y[tr], X[te])
                rows_out.append(dict(gas=gas, block_km=f"city:{city}", model=k, n=int(te.sum()),
                                     MAE=float(np.abs(y[te] - p).mean()), bias=float((p - y[te]).mean())))
    res = pd.DataFrame(rows_out); res.to_csv(os.path.join(a.out, "landuse_v2_results.csv"), index=False)
    pd.set_option("display.width", 220)
    print(res[res.model.isin(["geo_knn", "lgbm_s2", "lgbm_s2_geo"]) & res.R2.notna()]
          .pivot_table(index=["gas", "block_km"], columns="model", values="R2").round(3).to_string())
    city = res[res.block_km.astype(str).str.startswith("city")]
    if len(city): print(city.pivot_table(index=["gas", "block_km"], columns="model", values="MAE").round(3).to_string())
    json.dump(vars(a), open(os.path.join(a.out, "run_args.json"), "w"), indent=1)
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v2")
    ap.add_argument("--season", default="2023-01-01/2023-04-30")
    ap.add_argument("--max_cloud", type=float, default=15)
    ap.add_argument("--per_tile", type=int, default=3)
    ap.add_argument("--max_tiles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--min_obs", type=int, default=40)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    main(ap.parse_args())
