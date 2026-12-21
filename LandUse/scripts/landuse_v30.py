#!/usr/bin/env python3
"""landuse_v30.py - Kaggle version 30: is the land-cover growth real? Cross-check io-lulc against ESA WorldCover.

All growth results (versions 21-29) rest on one land-cover product (Impact Observatory / Esri io-lulc-annual-v02).
Version 29's largest projected increase sits in the Western Ghats on the Tamil Nadu-Kerala border, where io-lulc shows
> 3 pp/yr of built-area growth - implausible for that terrain. This version checks the land-cover input against an
independent product, ESA WorldCover 10 m (2020 v100, 2021 v200; Microsoft Planetary Computer), on the same 5 km grid:
  1. built-up LEVEL agreement per cell, io-lulc vs WorldCover, 2020 and 2021 (Pearson, mean, by region)
  2. built-up CHANGE 2020->2021 agreement (indicative only: ESA warns the two WorldCover versions use different
     algorithms, so their difference is not a validated change product)
  3. for io-lulc growth cells (the cells whose built-area trend drives the projection): is the built-up there seen by
     WorldCover at all? A growth cell is UNCONFIRMED when WorldCover 2021 built fraction < half the io-lulc 2021 built
     fraction (a level test, robust to the version change). Share by region; the Western Ghats box in particular.
  4. which io-lulc classes the growth came from (2019 -> 2023 class changes in growth cells, confirmed vs unconfirmed)
  5. writes unconfirmed_growth_cells.npy; the notebook then re-runs the version 29 projection with the SAME trained
     weights and those cells' growth switched off (landuse_v29.py --weights ... --exclude_growth ...).
WorldCover class fractions are cached as wc_{year}.parquet (reused from /kaggle/input when present).
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import TN_BBOX, s5p_grid, log
from landuse_v16 import regions_within
from landuse_v21 import CLASSES, NEIGH, io_years, slope, _get, PC

WC = "esa-worldcover"
WCC = {10: "trees", 20: "shrub", 30: "grass", 40: "crops", 50: "built", 60: "bare", 80: "water", 90: "wetland", 95: "mangrove"}
GHATS = (76.4, 9.3, 76.9, 10.0)          # lon0, lat0, lon1, lat1 of the suspicious Western Ghats patch (from v29 maps)


def wc_items(year):
    js = {"collections": [WC], "bbox": list(TN_BBOX), "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 50}
    fs = _get(f"{PC}/stac/v1/search", js)["features"]
    return [f for f in fs if str(f["properties"].get("start_datetime") or f["properties"].get("datetime"))[:4] == str(year)]


def wc_tile_counts(item, tf5, H, W, step):
    """class pixel counts per Sentinel-5P cell for one 3 x 3 degree WorldCover tile (EPSG:4326)."""
    import rasterio
    from rasterio.windows import from_bounds, Window
    from rasterio.enums import Resampling
    href = item["assets"]["map"]["href"] + "?" + _get(f"{PC}/sas/v1/token/{WC}")["token"]
    for k in range(4):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2"):
                with rasterio.open(href) as s:
                    win = from_bounds(*TN_BBOX, s.transform).intersection(Window(0, 0, s.width, s.height))
                    win = Window(int(win.col_off), int(win.row_off), int(win.width), int(win.height))
                    oh, ow = max(1, win.height // step), max(1, win.width // step)
                    x = s.read(1, window=win, out_shape=(oh, ow), resampling=Resampling.nearest)
                    wt = s.window_transform(win)
            break
        except Exception:
            if k == 3: raise
            time.sleep(5 * (k + 1))
    sx, sy = win.width / ow, win.height / oh
    lon = wt.c + (np.arange(ow) + 0.5) * sx * wt.a; lat = wt.f + (np.arange(oh) + 0.5) * sy * wt.e
    ci = np.floor((lon - tf5.c) / tf5.a).astype(int); ri = np.floor((lat - tf5.f) / tf5.e).astype(int)
    keys = sorted(WCC); lut = np.full(256, -1); lut[keys] = np.arange(len(keys))
    cnt = np.zeros(H * W * len(keys))
    okc = (ci >= 0) & (ci < W)
    for r0 in range(oh):
        if not (0 <= ri[r0] < H): continue
        cls = lut[x[r0]]; m = okc & (cls >= 0)
        if m.any(): cnt += np.bincount((ri[r0] * W + ci[m]) * len(keys) + cls[m], minlength=cnt.size)
    return cnt.reshape(H * W, len(keys))


def wc_years(years, tf5, H, W, a):
    res, todo = {}, []
    for y in years:
        hit = glob.glob(os.path.join(a.cache_dir, "**", f"wc_{y}.parquet"), recursive=True) if a.cache_dir else []
        if hit: res[y] = pd.read_parquet(hit[0]); log(f"WorldCover {y}: reused {hit[0]}")
        else: todo.append(y)
    for y in todo:
        its = wc_items(y); log(f"WorldCover {y}: {len(its)} tiles")
        acc = np.zeros((H * W, len(WCC)))
        with ThreadPoolExecutor(a.io_workers) as ex:
            for c in ex.map(lambda it: wc_tile_counts(it, tf5, H, W, a.step), its): acc += c
        tot = acc.sum(1)
        df = pd.DataFrame({f"wc_{WCC[k]}": acc[:, i] / np.maximum(tot, 1) for i, k in enumerate(sorted(WCC))}); df["wc_npx"] = tot
        assert (tot > 0).sum() > 3000 and df["wc_built"][tot > 0].max() > 0.3, "WorldCover reader sanity check failed"
        df.to_parquet(f"{a.out}/wc_{y}.parquet"); res[y] = df
    return res


def main(a):
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); pd.set_option("display.width", 250)
    tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    land = np.zeros(N, bool); land[np.load(a.land_cells)] = True
    years = list(range(2019, 2024)); tt = np.array(years, float)
    lc = io_years(years, tf5, H, W, a, a.out); wc = wc_years([2020, 2021], tf5, H, W, a)
    full = np.median(lc[2021]["lc_npx"].values[lc[2021]["lc_npx"].values > 0]); wfull = np.median(wc[2021]["wc_npx"].values[wc[2021]["wc_npx"].values > 0])
    ok = land & (reg != "sea/other") & np.logical_and.reduce([lc[y]["lc_npx"].values > 0.5 * full for y in years]) \
        & (wc[2020]["wc_npx"].values > 0.5 * wfull) & (wc[2021]["wc_npx"].values > 0.5 * wfull)
    log(f"cells with both products {ok.sum()}")
    B = {y: lc[y]["lc_built"].values for y in years}; WB = {y: wc[y]["wc_built"].values for y in (2020, 2021)}
    # growth cells exactly as in versions 24-29
    LS = np.stack([B[y] for y in years]); tc = tt - tt.mean()
    sl = (tc[:, None] * (LS - LS.mean(0))).sum(0) / (tc ** 2).sum()
    res_ = LS - (LS.mean(0) + tc[:, None] * sl); se = np.sqrt((res_ ** 2).sum(0) / (len(years) - 2) / (tc ** 2).sum())
    grow = ok & (sl > a.grow_thr) & (sl / np.maximum(se, 1e-9) > 2)
    unconf = grow & (WB[2021] < 0.5 * B[2021])
    gh = (lon > GHATS[0]) & (lon < GHATS[2]) & (lat > GHATS[1]) & (lat < GHATS[3])
    scopes = {"all": ok, "Tamil Nadu": ok & (reg == "Tamil Nadu"), **{r_: ok & (reg == r_) for r_ in NEIGH}, "Western Ghats box": ok & gh}
    # 1-2 agreement
    agr = []
    for nm, m in scopes.items():
        if m.sum() < 10: continue
        agr.append(dict(scope=nm, cells=int(m.sum()),
                        io_built_2020=B[2020][m].mean(), wc_built_2020=WB[2020][m].mean(), r_level_2020=np.corrcoef(B[2020][m], WB[2020][m])[0, 1],
                        io_built_2021=B[2021][m].mean(), wc_built_2021=WB[2021][m].mean(), r_level_2021=np.corrcoef(B[2021][m], WB[2021][m])[0, 1],
                        r_change_20_21=np.corrcoef(B[2021][m] - B[2020][m], WB[2021][m] - WB[2020][m])[0, 1],
                        io_trend_pp_yr=sl[m].mean() * 100, growth_cells=int((m & grow).sum()), unconfirmed=int((m & unconf).sum()),
                        unconfirmed_share=float((m & unconf).sum() / max((m & grow).sum(), 1))))
    agr = pd.DataFrame(agr)
    # 3 growth cells: io vs WorldCover built
    gc = pd.DataFrame({"cell": np.where(grow)[0], "region": reg[grow], "ghats": gh[grow], "io_trend_pp_yr": sl[grow] * 100,
                       "io_built_2019": B[2019][grow], "io_built_2021": B[2021][grow], "io_built_2023": B[2023][grow],
                       "wc_built_2020": WB[2020][grow], "wc_built_2021": WB[2021][grow], "unconfirmed": unconf[grow]})
    # 4 where the growth came from: io class change 2019 -> 2023 (pp), growth cells by status
    LCN = [f"lc_{v}" for v in CLASSES.values()]
    d = (lc[2023][LCN].values - lc[2019][LCN].values) * 100
    src = pd.DataFrame([dict(group=g, cells=int(m.sum()), **{c[3:]: d[m, i].mean() for i, c in enumerate(LCN)})
                        for g, m in {"growth confirmed": grow & ~unconf, "growth unconfirmed": unconf, "Western Ghats growth": grow & gh,
                                     "all cells": ok}.items() if m.sum()])
    wsrc = pd.DataFrame([dict(group=g, **{f"wc_{v}_2021": wc[2021][f"wc_{v}"].values[m].mean() for v in WCC.values()})
                         for g, m in {"growth confirmed": grow & ~unconf, "growth unconfirmed": unconf, "Western Ghats growth": grow & gh}.items() if m.sum()])
    np.save(f"{a.out}/unconfirmed_growth_cells.npy", np.where(unconf)[0])
    agr.to_csv(f"{a.out}/agreement.csv", index=False); gc.to_parquet(f"{a.out}/growth_cells.parquet"); src.to_csv(f"{a.out}/growth_sources.csv", index=False)
    wsrc.to_csv(f"{a.out}/growth_cells_worldcover_classes.csv", index=False)
    json.dump({"args": vars(a), "growth_cells": int(grow.sum()), "unconfirmed": int(unconf.sum()), "minutes": (time.time() - t0) / 60},
              open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print("\n=== Built-up: io-lulc vs ESA WorldCover on the 5 km grid ===\n" + agr.round(3).to_string(index=False))
    print("\n=== io-lulc class change 2019 -> 2023 (pp) in growth cells ===\n" + src.round(2).to_string(index=False))
    print("\n=== WorldCover 2021 class fractions in growth cells ===\n" + wsrc.round(3).to_string(index=False))
    print(f"\ngrowth cells {grow.sum()}, unconfirmed by WorldCover {unconf.sum()} ({unconf.sum() / max(grow.sum(), 1):.1%})")
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v30"); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--grow_thr", type=float, default=0.005)
    main(ap.parse_args())
