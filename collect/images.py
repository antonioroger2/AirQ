"""Sentinel-2 images of every place: 15 band layers averaged to 80 x 80 pixels of 1.37 km, the spread inside every 5.5 km cell
and the clear share. Stored as reflectance x 40000 (0 = missing)."""

import csv
import io
import datetime as dt
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from sources import *

PLACES = open("places/new_places.csv").read()  # about 1,500 places used for training only


def shrink(x, scl):
    """15 x 320 x 320 numbers (reflectance x 10000, 0 = empty) -> clear-pixel means at 80 x 80, spread of log at 20 x 20, clear share in 1/16"""
    ok = np.isin(scl, (4, 5, 6, 7)) & (x > 0).all(0)
    v = np.where(ok, x, 0).astype(np.float32)
    r = lambda q, n: q.reshape(*q.shape[:-2], 320 // n, n, 320 // n, n).sum((-3, -1))
    n4 = r(ok.astype(np.float32), 4)
    n16 = r(ok.astype(np.float32), 16)
    M = np.where(n4 >= 4, np.clip(np.round(r(v, 4) / np.maximum(n4, 1) * 4), 1, 65535), 0).astype(np.uint16)
    l = np.where(ok, np.log(np.maximum(x, 1).astype(np.float32)), 0)
    m = r(l, 16) / np.maximum(n16, 1)
    sd = np.sqrt(np.maximum(r(l * l, 16) / np.maximum(n16, 1) - m * m, 0))
    return M, np.where(n16 >= 32, np.clip(np.round(sd * 10000), 0, 65535), 0).astype(np.uint16), n4.astype(np.uint8)


def series_tile(job):
    os.environ.update(ENV)
    tile, nmax, out, stop = job
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    try:
        if time.time() > stop:
            return tile, "time limit"
        idx = l1c_index(tile)
        its = [i for i in history_items(tile, 10**6) if i["day"] in idx]
        found = len(its)
        its = thin(its, nmax)
        er = []

        def one(i):
            import rasterio
            from rasterio.enums import Resampling

            for k in range(2):
                try:
                    with rasterio.open("/vsicurl/" + i["href"]["SCL"]) as f:
                        s = f.read(1, out_shape=(PX_, PX_), resampling=Resampling.nearest)
                    if np.isin(s, (4, 5, 6, 7)).mean() < 0.3:
                        return None
                    x, s, tr, crs = world_scene(i, idx[i["day"]])
                    return (*shrink(x, s), tr.c, tr.f, crs.to_epsg())
                except Exception as e:
                    err = repr(e)[:120]
            er.append(err)

        with ThreadPoolExecutor(12) as ex:
            R = list(ex.map(one, its))
        k = [n for n, r in enumerate(R) if r is not None and (r[2] >= 4).mean() > 0.2]
        if len(k) < 4:
            return tile, f"{len(k)} readable of {len(its)}; {er[:1]}"
        its, R = [its[n] for n in k], [R[n] for n in k]
        x0, y0, ep = R[0][3:]
        crs = f"EPSG:{ep}"
        (lon,), (lat,) = transform(crs, "EPSG:4326", [x0 + 54900], [y0 - 54900])
        d80 = from_origin(x0, y0, 109800 / 80, 109800 / 80)
        per = lambda s: (s[:4], (dt.date(int(s[:4]), int(s[4:6]), int(s[6:])).timetuple().tm_yday - 1) // 8)
        U = {per(i["day"]): i["day"] for i in its}

        def em(d):
            try:
                e = modis_tile(d, lat, lon, d80, crs).astype(np.float32)
                return np.where(np.isfinite(e), np.clip(np.round((e - 0.49) / 0.002), 1, 255), 0).astype(np.uint8)
            except Exception as e:
                er.append("modis " + repr(e)[:100])
                return np.zeros((3, 80, 80), np.uint8)

        with ThreadPoolExecutor(8) as ex:
            E = dict(zip(U, ex.map(em, U.values())))
        E = np.stack([E[per(i["day"])] for i in its])
        np.savez_compressed(
            f"{out}/i_{tile}.npz",
            X=np.stack([r[0] for r in R]),
            S=np.stack([r[1] for r in R]),
            C=np.stack([r[2] for r in R]),
            E=E,
            day=np.array([int(i["day"]) for i in its]),
            sun=np.array([i["sun"] or np.nan for i in its], np.float32),
            lat=lat,
            lon=lon,
            x0=x0,
            y0=y0,
            epsg=ep,
        )
        return tile, dict(
            tile=tile,
            found=found,
            kept=len(R),
            first=its[0]["day"],
            last=its[-1]["day"],
            errors=len(er),
            first_error=er[:1],
            modis=round(float((E > 0).mean()), 2),
            mb=round(os.path.getsize(f"{out}/i_{tile}.npz") / 1e6, 1),
        )
    except Exception:
        import traceback

        return tile, traceback.format_exc()[-400:]


def tiles():
    import glob

    F = {}
    for f in sorted(glob.glob("/kaggle/input/**/w_*.npz", recursive=True)):
        F.setdefault(os.path.basename(f)[2:-4], f)
    return F


def check(out, F):
    """the same date must give the same numbers as the first collection"""
    for t in F:
        if not os.path.exists(f"{out}/i_{t}.npz"):
            continue
        a, b = np.load(f"{out}/i_{t}.npz"), np.load(F[t])
        c = sorted(set(a["day"]) & set(b["day"]))
        for d in c[:2]:
            M, S, C = shrink(b["X"][list(b["day"]).index(d)], b["scl"][list(b["day"]).index(d)])
            i = list(a["day"]).index(d)
            log(
                "CHECK",
                t,
                d,
                "largest difference",
                int(np.abs(M.astype(int) - a["X"][i]).max()),
                "spread",
                int(np.abs(S.astype(int) - a["S"][i]).max()),
            )
        log(t, "shared dates", len(c), "lat/lon", float(a["lat"] - b["lat"]), float(a["lon"] - b["lon"]))


def images_main(out, shard, shards, nmax, hours, only=None):
    import pandas as pd
    from concurrent.futures import as_completed

    t0 = time.time()
    F = tiles()
    T = only or sorted(F)[shard::shards]
    log(len(F), "places,", len(T), "here")
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(series_tile, (t, nmax, out, t0 + hours * 3600)) for t in T])):
            t, r = f.result()
            rows += [r] if isinstance(r, dict) else []
            pd.DataFrame(rows).to_csv(f"{out}/images_index_{shard}.csv", index=False)
            if k < 5 or k % 20 == 0 or not isinstance(r, dict):
                log(k + 1, t, r)
    if only:
        check(out, {t: F[t] for t in only})
    log(
        "done",
        len(rows),
        "places",
        sum(r["kept"] for r in rows),
        "dates",
        round(sum(r["mb"] for r in rows) / 1e3, 2),
        "GB",
        round((time.time() - t0) / 60, 1),
        "min; read errors",
        sum(r["errors"] for r in rows),
    )


def more_places():
    """tile -> corner, projection, centre (centre from the corner, exactly as series_tile does it)"""
    from pyproj import Transformer

    P = {}
    for q in csv.DictReader(io.StringIO(PLACES)):
        x0, y0, ep = int(q["x0"]), int(q["y0"]), int(q["epsg"])
        lon, lat = Transformer.from_crs(f"EPSG:{ep}", "EPSG:4326", always_xy=True).transform(x0 + 54900, y0 - 54900)
        P[q["tile"]] = dict(q, x0=x0, y0=y0, epsg=ep, lat=float(lat), lon=float(lon))
    return P


def more_images(out, shard, shards, hours, only=None):
    """the 25 dates are picked from the clear ones; a few spare dates replace images that turn out cloudy or broken"""
    import pandas as pd
    from concurrent.futures import as_completed

    t0 = time.time()
    P = more_places()
    T = only or sorted(P)[shard::shards]
    log(len(P), "places,", len(T), "here")
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(series_tile, (t, 28, out, t0 + hours * 3600)) for t in T])):
            t, r = f.result()
            if isinstance(r, dict):
                z = np.load(f"{out}/i_{t}.npz")
                r["same_corner"] = (int(z["x0"]), int(z["y0"]), int(z["epsg"])) == tuple(
                    P[t][q] for q in ("x0", "y0", "epsg")
                )
                rows.append(r)
            if k < 5 or k % 25 == 0 or not isinstance(r, dict) or not r["same_corner"]:
                log(k + 1, t, r, round((time.time() - t0) / 60, 1), "min")
            if k % 25 == 0:
                pd.DataFrame(rows).to_csv(f"{out}/images_index_{shard}.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/images_index_{shard}.csv", index=False)
    log(
        "done",
        len(rows),
        "of",
        len(T),
        "places",
        sum(r["kept"] for r in rows),
        "dates",
        round(sum(r["mb"] for r in rows) / 1e3, 2),
        "GB",
        round((time.time() - t0) / 60, 1),
        "min; read errors",
        sum(r["errors"] for r in rows),
        "| wrong corner",
        sum(not r["same_corner"] for r in rows),
    )
