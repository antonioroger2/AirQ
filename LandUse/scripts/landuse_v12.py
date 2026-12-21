#!/usr/bin/env python3
"""landuse_v12.py - land-use pollution signatures from native-resolution Sentinel-2 surface reflectance.

Rule: learn pollution signatures from land use (Sentinel-2 surface reflectance), not from temporal or climatic
patterns. No gas history, no climatology, no calendar and no weather (no ERA5) go into any model input.

Changes from landuse_v2.py (the first v12 draft):
  * two season composites (dry Jan-Apr, SW-monsoon Jun-Sep) so cropland, forest and built-up separate by phenology
  * terrain CONTROL: Copernicus DEM (GLO-90). Column amounts fall with surface elevation (less air above high
    ground), and Sentinel-2 sees forest on hills, so a Sentinel-2 model can score by proxying terrain. Elevation is
    used only in baselines and in the strict comparison  S2+geo+DEM  minus  geo+DEM ; it is never reported as a
    Sentinel-2 skill.
  * repeated block assignments (seeds) -> mean and spread instead of one draw
  * attribution: grouped permutation importance (by feature type and by spatial scale) and a label-shuffle null
  * hotspot check at known sources, error by dominant land-cover class, out-of-fold predictions saved for maps

Step 1  features : Sentinel-2 L2A from Earth Search (AWS, public COGs, no login), read at 20 m, cloud-masked with
                   SCL, median composite per MGRS tile per season. Every 20 m pixel is assigned to its Sentinel-5P
                   cell; per-cell statistics (means, std, NDVI/NDBI percentiles, land-cover fractions, built-up edge
                   density) plus context rings of ~5, 16, 27 and 50 km.
Step 2  target   : long-term mean Sentinel-5P column per cell (2019-2023), log scale for NO2 and CO.
Step 3  test     : spatial block K-fold (~20, 40, 80 km blocks, buffer removed from training), repeated over seeds,
                   and leave-one-city-out. Baselines: mean, geography (kNN lat/lon), geography+terrain (LightGBM).
"""
import argparse, glob, json, os, re, time
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")   # public buckets (Copernicus DEM is s3://), anonymous access
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio
from rasterio.enums import Resampling
from pyproj import Transformer

STAC = "https://earth-search.aws.element84.com/v1"
TN_BBOX = (76.2, 8.0, 80.4, 13.6)
ASSETS = ["blue", "green", "red", "nir", "swir16", "swir22", "scl"]
GOOD_SCL = (4, 5, 6, 7)                   # vegetation, bare soil, water, unclassified
HB = 64                                   # histogram bins on [-1, 1] for index percentiles
GASES = ["NO2", "CO", "SO2"]
CITIES = {"Chennai": (80.27, 13.08), "Coimbatore": (76.96, 11.02), "Madurai": (78.12, 9.93),
          "Tiruchirappalli": (78.70, 10.80), "Salem": (78.15, 11.66), "Thoothukudi": (78.13, 8.76),
          "Hosur": (77.83, 12.74), "Neyveli": (79.48, 11.60), "Mettur": (77.80, 11.79)}
# approximate locations of known emission sources (cell-level check, ~5 km cells)
SOURCES = {"Ennore/North Chennai TPS": (80.32, 13.24), "Manali refineries": (80.26, 13.17),
           "Mettur TPS": (77.81, 11.77), "Neyveli lignite TPS": (79.45, 11.56),
           "Thoothukudi TPS": (78.16, 8.76), "SIPCOT Cuddalore": (79.76, 11.70),
           "SIPCOT Sriperumbudur": (79.95, 12.96), "SIPCOT Hosur": (77.83, 12.73)}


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


def cell_index(lon, lat, tf5, H, W):
    ci = np.floor((lon - tf5.c) / tf5.a).astype(int); ri = np.floor((lat - tf5.f) / tf5.e).astype(int)
    inn = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
    return ri * W + ci, inn


# ----------------------------------------------------------------------------- Sentinel-2 at 20 m
def search(season, max_cloud, per_tile):
    from pystac_client import Client
    items = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=TN_BBOX, datetime=season,
                                          query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=5000).items())
    tiles = {}
    for it in items: tiles.setdefault(it.properties.get("grid:code") or it.properties.get("s2:mgrs_tile"), []).append(it)
    pick = {t: sorted(v, key=lambda i: i.properties["eo:cloud_cover"])[:per_tile] for t, v in tiles.items()}
    log(f"Earth Search {season}: {len(items)} scenes <{max_cloud}% cloud, {len(pick)} tiles, up to {per_tile} per tile")
    return pick


def read_band(href, shape=None):
    for k in range(4):
        try:
            with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
                with rasterio.open(href) as s:
                    x = s.read(1, out_shape=shape, resampling=Resampling.average) if shape else s.read(1)
                    tf = s.transform if shape is None else s.transform * s.transform.scale(s.width / shape[1], s.height / shape[0])
                    return x, tf, s.crs, s.nodata
        except Exception:
            if k == 3: raise
            time.sleep(3 * (k + 1))


def tile_features(tile, items, tf5, H, W, out_dir, tag):
    """median 20 m composite of one MGRS tile for one season, accumulated onto the S5P grid; cached per tile."""
    path = os.path.join(out_dir, f"{tag}_{tile}.npz")
    if os.path.exists(path): return path
    shape = (5490, 5490)
    masks, tfm, crs = [], None, None
    for it in items:
        scl, tfm, crs, _ = read_band(it.assets["scl"].href, shape)
        masks.append(np.isin(scl, GOOD_SCL)); del scl
    b = {}
    for a in ASSETS[:-1]:                                     # one band at a time keeps memory near 1 GB per tile
        st = np.full((len(items),) + shape, np.nan, np.float32)
        for k, it in enumerate(items):
            x, _, _, _ = read_band(it.assets[a].href, shape)
            rb = (it.assets[a].extra_fields.get("raster:bands") or [{}])[0]
            sc = rb.get("scale", 1e-4)
            off = 0.0 if it.properties.get("earthsearch:boa_offset_applied") else rb.get("offset", 0.0)
            np.copyto(st[k], x.astype(np.float32) * sc + off, where=masks[k] & (x > 0)); del x
        with np.errstate(all="ignore"): b[a] = np.nanmedian(st, 0) if len(items) > 1 else st[0]
        del st
    del masks
    valid = np.isfinite(b["red"]) & np.isfinite(b["swir16"])
    rows, cols = np.nonzero(valid)
    xs = tfm.c + (cols + 0.5) * tfm.a; ys = tfm.f + (rows + 0.5) * tfm.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    cell, inn = cell_index(lon, lat, tf5, H, W)
    rows, cols, cell = rows[inn], cols[inn], cell[inn]
    v = lambda a: b[a][rows, cols]
    nd = lambda x, y: np.clip((x - y) / (x + y + 1e-6), -1, 1)
    B2, B3, B4, B8, B11, B12 = v("blue"), v("green"), v("red"), v("nir"), v("swir16"), v("swir22")
    ndvi, ndbi, mndwi = nd(B8, B4), nd(B11, B8), nd(B3, B11)
    bsi = nd(B11 + B4, B8 + B2)
    built = (ndbi > 0) & (ndvi < 0.2); veg = ndvi > 0.4; water = mndwi > 0.2; bare = (bsi > 0.1) & (ndvi < 0.2) & ~built
    bm = np.zeros(shape, bool); bm[rows, cols] = built
    edge = bm & ~(np.roll(bm, 1, 0) & np.roll(bm, -1, 0) & np.roll(bm, 1, 1) & np.roll(bm, -1, 1))
    edge = edge[rows, cols]
    cont = np.stack([B2, B3, B4, B8, B11, B12, ndvi, ndbi, mndwi, bsi])
    N = H * W
    cnt = np.bincount(cell, minlength=N).astype(np.float64)
    s1 = np.stack([np.bincount(cell, c, N) for c in cont]); s2 = np.stack([np.bincount(cell, c * c, N) for c in cont])
    fr = np.stack([np.bincount(cell, m.astype(float), N) for m in (built, veg, water, bare, edge)])
    hb = lambda x: np.clip((np.nan_to_num((x + 1) / 2 * HB, nan=HB / 2)).astype(int), 0, HB - 1)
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
    return df, n.reshape(H, W)


def boxmean(a, w, r):
    k = 2 * r + 1; pa = np.pad(a * w, r); pw = np.pad(w, r)
    ca = np.pad(pa.cumsum(0).cumsum(1), ((1, 0), (1, 0))); cw = np.pad(pw.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    S = lambda c: c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return S(ca) / np.maximum(S(cw), 1e-9)


def add_context(df, H, W, valid, radii=(1, 3, 5, 9)):
    w = valid.astype(float)
    out = {c: df[c].values for c in df.columns}
    for r in radii:
        for c in df.columns:
            out[f"r{r}_{c}"] = boxmean(np.nan_to_num(df[c].values.reshape(H, W)), w, r).reshape(-1)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- terrain control (not a S2 feature)
def dem_features(tf5, H, W):
    """per-cell mean / std / max elevation from Copernicus GLO-90 (public, Earth Search)."""
    from pystac_client import Client
    items = list(Client.open(STAC).search(collections=["cop-dem-glo-90"], bbox=TN_BBOX).items())
    N = H * W; s1 = np.zeros(N); s2 = np.zeros(N); n = np.zeros(N); mx = np.full(N, -1e9)
    for it in items:
        z, t, _, nod = read_band(it.assets["data"].href)
        z = z.astype(np.float64)
        rows, cols = np.nonzero(np.isfinite(z) & ((z != nod) if nod is not None else True))
        lon = t.c + (cols + 0.5) * t.a; lat = t.f + (rows + 0.5) * t.e
        cell, inn = cell_index(lon, lat, tf5, H, W)
        cell, zz = cell[inn], z[rows[inn], cols[inn]]
        s1 += np.bincount(cell, zz, N); s2 += np.bincount(cell, zz * zz, N); n += np.bincount(cell, minlength=N)
        np.maximum.at(mx, cell, zz)
    m = np.maximum(n, 1); mu = s1 / m
    log(f"DEM: {len(items)} GLO-90 tiles, {(n > 0).sum()} cells covered")
    return pd.DataFrame({"elev_mean": mu, "elev_std": np.sqrt(np.maximum(s2 / m - mu ** 2, 0)),
                         "elev_max": np.where(n > 0, mx, 0.0)})


# ----------------------------------------------------------------------------- evaluation
def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def metrics(y, p):
    from scipy.stats import spearmanr
    top = y >= np.quantile(y, 0.9); ptop = p >= np.quantile(p, 0.9)
    return dict(R2=r2(y, p), pearson=float(np.corrcoef(y, p)[0, 1]), spearman=float(spearmanr(y, p)[0]),
                MAE=float(np.abs(y - p).mean()), top10_precision=float((top & ptop).sum() / max(ptop.sum(), 1)))


def make_model(name, seed=0):
    if name == "geo_knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(10, weights="distance")
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                             random_state=seed, n_jobs=4, verbose=-1)


def fit_predict(name, Xtr, ytr, Xte, seed=0):
    if name == "mean": return np.full(len(Xte), ytr.mean())
    return make_model(name, seed).fit(Xtr, ytr).predict(Xte)


def dilate(m, r):
    out = m.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1): out |= np.roll(np.roll(m, di, 0), dj, 1)
    return out


def block_folds(valid, H, W, block, folds, seed):
    rng = np.random.default_rng(seed)
    off = rng.integers(0, block, 2)                            # random grid offset: block edges move between seeds
    bid = ((np.arange(H)[:, None] + off[0]) // block) * 1000 + (np.arange(W)[None, :] + off[1]) // block
    ub = np.unique(bid[valid]); assign = dict(zip(ub, rng.permutation(len(ub)) % folds))
    return np.vectorize(lambda b: assign.get(b, -1))(bid)


def run_cv(designs, y, valid, H, W, block, folds=5, buffer=2, seed=0, hook=None):
    fold = block_folds(valid, H, W, block, folds, seed)
    vi = np.where(valid.reshape(-1))[0]
    preds = {k: np.full(len(vi), np.nan) for k in designs}
    for f in range(folds):
        te = fold.reshape(-1)[vi] == f
        tr = ~dilate((fold == f) & valid, buffer).reshape(-1)[vi]
        for k, X in designs.items():
            preds[k][te] = fit_predict(k, X[tr], y[tr], X[te], seed)
        if hook: hook(tr, te)
    return preds


def feature_groups(cols):
    """group S2 columns by what they describe and by spatial scale (for grouped permutation)."""
    kind, scale = {}, {}
    for i, c in enumerate(cols):
        m = re.match(r"(r(\d+)_)?(s\d+_)?(.*)", c); base = m.group(4)
        k = ("season difference" if base.startswith("d_") else
             "land-cover fractions" if base.startswith("frac_") else
             "index percentiles" if re.match(r"p\d+_", base) else
             "spectral indices" if re.search(r"(NDVI|NDBI|MNDWI|BSI)$", base) else "band reflectance")
        kind.setdefault(k, []).append(i)
        scale.setdefault("local cell (5 km)" if not m.group(1) else f"ring r{m.group(2)} (~{(2 * int(m.group(2)) + 1) * 5.5:.0f} km)", []).append(i)
    return kind, scale


def attribution(Xs2, cols, y, valid, H, W, block, seed=0, reps=3):
    """grouped permutation importance on held-out blocks + label-shuffle null."""
    kind, scale = feature_groups(cols)
    groups = {**{f"type: {k}": v for k, v in kind.items()}, **{f"scale: {k}": v for k, v in scale.items()},
              "ALL Sentinel-2 features": list(range(len(cols)))}
    fold = block_folds(valid, H, W, block, 5, seed)
    vi = np.where(valid.reshape(-1))[0]
    base = np.full(len(vi), np.nan); perm = {g: np.full((reps, len(vi)), np.nan) for g in groups}
    null = np.full(len(vi), np.nan); rng = np.random.default_rng(seed)
    for f in range(5):
        te = fold.reshape(-1)[vi] == f
        tr = ~dilate((fold == f) & valid, 2).reshape(-1)[vi]
        m = make_model("lgbm", seed).fit(Xs2[tr], y[tr]); Xte = Xs2[te]
        base[te] = m.predict(Xte)
        for g, idx in groups.items():
            for r_ in range(reps):
                Xp = Xte.copy(); Xp[:, idx] = Xte[rng.permutation(len(Xte))][:, idx]   # joint row shuffle of the group
                perm[g][r_, te] = m.predict(Xp)
        null[te] = make_model("lgbm", seed).fit(Xs2[tr], rng.permutation(y[tr])).predict(Xte)
    b = r2(y, base)
    rows = [dict(group=g, n_features=len(groups[g]), R2_drop=float(b - np.mean([r2(y, p) for p in perm[g]])))
            for g in groups]
    rows.append(dict(group="NULL: model trained on shuffled targets (R2, should be <= 0)", n_features=len(cols), R2_drop=r2(y, null)))
    return b, pd.DataFrame(rows)


def main(a):
    os.makedirs(a.out, exist_ok=True); tdir = os.path.join(a.out, "tiles"); os.makedirs(tdir, exist_ok=True)
    if a.cache_dir:                                          # reuse per-tile composites from an earlier run (same seasons / per_tile / max_cloud)
        import shutil
        hits = glob.glob(os.path.join(a.cache_dir, "**", "s*_MGRS-*.npz"), recursive=True)
        for h in hits:
            d = os.path.join(tdir, os.path.basename(h))
            if not os.path.exists(d): shutil.copy(h, d)
        log(f"tile cache: {len(hits)} composites reused from {a.cache_dir}")
    tf5, H, W = s5p_grid(a.s5p_dir)
    log(f"S5P grid {H}x{W}, cell {tf5.a:.4f} deg")
    rows, cols_ = np.mgrid[:H, :W]
    lon = tf5.c + (cols_ + 0.5) * tf5.a; lat = tf5.f + (rows + 0.5) * tf5.e
    # ---- step 1: Sentinel-2 features, one block of columns per season
    dem = dem_features(tf5, H, W)                            # terrain control first: fail fast, before 2 h of S2 reads
    seasons = a.seasons.split(",")
    tables, npx0 = [], None
    for si, season in enumerate(seasons):
        pick = search(season, a.max_cloud, a.per_tile)
        if a.max_tiles: pick = dict(sorted(pick.items())[:a.max_tiles])
        paths, t0 = [], time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(tile_features, t, it, tf5, H, W, tdir, f"s{si}"): t for t, it in pick.items()}
            for k, fu in enumerate(futs):
                try: paths.append(fu.result()); log(f"season {si} tile {futs[fu]} done ({k + 1}/{len(futs)}, {time.time() - t0:.0f}s)")
                except Exception as e: log(f"season {si} tile {futs[fu]} FAILED: {e!r}")
        assert paths, f"no Sentinel-2 tile succeeded for {season}"
        df, npx = cell_table(paths, H, W)
        if npx0 is None: npx0 = npx
        tables.append(df.add_prefix(f"s{si}_"))
    s2 = pd.concat(tables, axis=1)
    if len(seasons) > 1:                                     # phenology: change of greenness / built-up signal between seasons
        for c in ["mean_NDVI", "mean_NDBI", "frac_veg", "frac_bare"]:
            s2[f"d_{c}"] = s2[f"s1_{c}"] - s2[f"s0_{c}"]
    land = npx0 > 0.5 * 275 * 275
    s2 = add_context(s2, H, W, land)
    s2cols = list(s2.columns)
    feat = pd.concat([pd.DataFrame({"lon": lon.reshape(-1), "lat": lat.reshape(-1)}), dem, s2], axis=1)
    feat.to_parquet(os.path.join(a.out, "cell_features.parquet"))
    log(f"features: {len(s2cols)} Sentinel-2 per cell; land cells with >=50% S2 coverage: {land.sum()}")
    # ---- step 2/3: target and tests
    tgt, nobs = s5p_target(a.s5p_dir, a.y0, a.y1, H, W)
    res, attr_all, hot, lcls, oof_all = [], [], [], [], []
    geo_cols, dem_cols = ["lon", "lat"], ["lon", "lat", "elev_mean", "elev_std", "elev_max"]
    for p_i, gas in enumerate(GASES):
        valid = land & (nobs[p_i] >= a.min_obs)
        vflat = valid.reshape(-1)
        y = tgt[p_i][valid]
        if gas in ("NO2", "CO"): y = np.log(y)
        Xs2 = s2[s2cols].values[vflat]; Xgeo = feat[geo_cols].values[vflat]; Xdem = feat[dem_cols].values[vflat]
        designs = {"mean": Xgeo, "geo_knn": Xgeo, "geo_dem": Xdem, "lgbm_s2": Xs2,
                   "lgbm_s2_geo": np.hstack([Xs2, Xgeo]), "lgbm_s2_geo_dem": np.hstack([Xs2, Xdem])}
        log(f"{gas}: {len(y)} cells")
        for block in a.blocks:
            for seed in range(a.seeds):
                P = run_cv(designs, y, valid, H, W, block, seed=seed)
                for k, p in P.items():
                    res.append(dict(gas=gas, block_km=round(block * 5.5), seed=seed, model=k, n=len(y), **metrics(y, p)))
                if seed == 0:
                    oof_all.append(pd.DataFrame({"gas": gas, "block_km": round(block * 5.5), "cell": np.where(vflat)[0],
                                                 "y": y, **{k: v for k, v in P.items()}}))
            s = pd.DataFrame(res); s = s[(s.gas == gas) & (s.block_km == round(block * 5.5))].groupby("model").R2.mean()
            log(f"{gas} ~{block * 5.5:.0f} km blocks (mean of {a.seeds} seeds): S2-only {s.lgbm_s2:.3f} | geo {s.geo_knn:.3f} | "
                f"geo+terrain {s.geo_dem:.3f} | S2+geo {s.lgbm_s2_geo:.3f} | S2+geo+terrain {s.lgbm_s2_geo_dem:.3f} | "
                f"land use adds over geo+terrain {s.lgbm_s2_geo_dem - s.geo_dem:+.3f}")
        # attribution at the middle block size
        ab = a.blocks[len(a.blocks) // 2]
        b0, at = attribution(Xs2, s2cols, y, valid, H, W, ab)
        at.insert(0, "gas", gas); at.insert(1, "block_km", round(ab * 5.5)); at.insert(2, "base_R2", b0); attr_all.append(at)
        log(f"{gas} attribution (~{ab * 5.5:.0f} km):\n" + at.sort_values("R2_drop", ascending=False).to_string(index=False))
        # hotspot check and error by land-cover class at the largest block (hardest test)
        o = oof_all[-1]; cell_of = {c: i for i, c in enumerate(o.cell.values)}
        pct = lambda v: pd.Series(v).rank(pct=True).values
        rk = {k: pct(o[k].values) for k in ("y", "geo_knn", "geo_dem", "lgbm_s2", "lgbm_s2_geo_dem")}
        for name, (sx, sy) in SOURCES.items():
            c, inn = cell_index(np.array([sx]), np.array([sy]), tf5, H, W)
            if not inn[0] or c[0] not in cell_of: continue
            i = cell_of[c[0]]
            hot.append(dict(gas=gas, source=name, **{f"pct_{k}": round(float(v[i]), 3) for k, v in rk.items()}))
        fr = s2[[f"s0_frac_{c}" for c in ("built", "veg", "water", "bare")]].values[vflat]
        dom = np.array(["built", "veg", "water", "bare"])[fr.argmax(1)]
        for cl in np.unique(dom):
            m = dom == cl
            lcls.append(dict(gas=gas, dominant_class=cl, n=int(m.sum()),
                             **{f"MAE_{k}": float(np.abs(o[k].values[m] - o.y.values[m]).mean()) for k in ("geo_knn", "geo_dem", "lgbm_s2", "lgbm_s2_geo_dem")}))
        # leave-one-city-out (30 km disc held out, 2-cell buffer)
        for city, (cx, cy) in CITIES.items():
            d = np.hypot((lon - cx) * 108, (lat - cy) * 111)
            te_m = (d < 30) & valid
            if te_m.sum() < 10: continue
            tr_m = valid & ~dilate(te_m, 2)
            te = te_m.reshape(-1)[vflat]; tr = tr_m.reshape(-1)[vflat]
            for k in ("geo_knn", "geo_dem", "lgbm_s2", "lgbm_s2_geo_dem"):
                p = fit_predict(k, designs[k][tr], y[tr], designs[k][te])
                res.append(dict(gas=gas, block_km=f"city:{city}", seed=0, model=k, n=int(te.sum()), **metrics(y[te], p),
                                bias=float((p - y[te]).mean())))
    res = pd.DataFrame(res); res.to_csv(os.path.join(a.out, "results_all.csv"), index=False)
    pd.concat(attr_all).to_csv(os.path.join(a.out, "attribution.csv"), index=False)
    pd.DataFrame(hot).to_csv(os.path.join(a.out, "hotspots.csv"), index=False)
    pd.DataFrame(lcls).to_csv(os.path.join(a.out, "error_by_landcover.csv"), index=False)
    pd.concat(oof_all).to_parquet(os.path.join(a.out, "oof_predictions.parquet"))
    pd.set_option("display.width", 250)
    blk = res[~res.block_km.astype(str).str.startswith("city")].copy()
    summ = blk.groupby(["gas", "block_km", "model"]).agg(R2=("R2", "mean"), R2_sd=("R2", "std"), spearman=("spearman", "mean"),
                                                         top10=("top10_precision", "mean")).reset_index()
    summ.to_csv(os.path.join(a.out, "summary_blocks.csv"), index=False)
    print("\n=== Spatial block CV, R2 (mean over seeds) ===")
    print(summ.pivot_table(index=["gas", "block_km"], columns="model", values="R2").round(3).to_string())
    print("\n=== R2 spread across seeds (sd) ===")
    print(summ.pivot_table(index=["gas", "block_km"], columns="model", values="R2_sd").round(3).to_string())
    print("\n=== top-10% hotspot precision ===")
    print(summ.pivot_table(index=["gas", "block_km"], columns="model", values="top10").round(3).to_string())
    city = res[res.block_km.astype(str).str.startswith("city")]
    print("\n=== Leave-one-city-out, MAE (log units for NO2/CO) ===")
    print(city.pivot_table(index=["gas", "block_km"], columns="model", values="MAE").round(3).to_string())
    print("\n=== Known sources: percentile of observed vs predicted (largest blocks) ===")
    print(pd.DataFrame(hot).to_string(index=False))
    print("\n=== Error by dominant land-cover class (largest blocks) ===")
    print(pd.DataFrame(lcls).round(3).to_string(index=False))
    json.dump(vars(a), open(os.path.join(a.out, "run_args.json"), "w"), indent=1)
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v12")
    ap.add_argument("--seasons", default="2023-01-01/2023-04-30,2023-06-01/2023-09-30")
    ap.add_argument("--max_cloud", type=float, default=20)
    ap.add_argument("--per_tile", type=int, default=3)
    ap.add_argument("--max_tiles", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--y0", type=int, default=2019); ap.add_argument("--y1", type=int, default=2023)
    ap.add_argument("--min_obs", type=int, default=40)
    ap.add_argument("--cache_dir", default="", help="folder of s{season}_{tile}.npz from an earlier run")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16])
    main(ap.parse_args())
