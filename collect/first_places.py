"""Picks the first 499 places: power-plant regions, other regions and random points on land, with 16 points over Tamil Nadu.
Power plants only help to choose places. Country and plants are never a model input."""

import datetime as dt
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from sources import *

TN_PTS = [
    (11.57, 79.45),
    (11.77, 77.81),
    (8.77, 78.14),
    (13.24, 80.3),
    (13.0, 79.6),
    (11.0, 77.0),
    (9.9, 78.1),
    (10.8, 78.7),
    (12.5, 78.2),
    (12.95, 77.6),
    (9.6, 77.2),
    (10.4, 79.3),
    (12.2, 79.2),
    (8.7, 77.5),
    (11.3, 76.6),
    (12.3, 76.7),
]


def places(seed=0):
    import pandas as pd, io

    g = pd.read_csv(
        io.BytesIO(
            get(
                "https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database/global_power_plant_database.csv"
            )
        ),
        low_memory=False,
    )[["country", "name", "capacity_mw", "latitude", "longitude", "primary_fuel"]]
    r = np.random.default_rng(seed)
    g = g[(g.latitude.abs() < 60) & (g.longitude.abs() < 174)]
    th = g[g.primary_fuel.isin(["Coal", "Gas", "Oil", "Petcoke"])]
    tn = lambda d: d.latitude.between(8, 13.6) & d.longitude.between(76.2, 80.5)
    out = [("TN", "IND", a, o) for a, o in TN_PTS]
    big = th[(th.capacity_mw >= 500) & ~tn(th)].sample(frac=1, random_state=seed)
    cap = {"IND": 26, "CHN": 22, "USA": 14}
    out += [
        ("plant", q.country, q.latitude, q.longitude)
        for c, d in big.groupby("country")
        for q in d.head(cap.get(c, 3)).itertuples()
    ]
    tl, to = th.latitude.values, th.longitude.values
    far = lambda a, o: np.min(np.hypot(tl - a, (to - o) * np.cos(np.radians(a)))) > 1.2
    oth = g[~g.primary_fuel.isin(["Coal", "Gas", "Oil", "Petcoke"]) & ~tn(g)].sample(frac=1, random_state=seed)
    n = {}
    for q in oth.itertuples():
        if n.get(q.country, 0) < (12 if q.country == "IND" else 2) and far(q.latitude, q.longitude):
            n[q.country] = n.get(q.country, 0) + 1
            out.append(("other", q.country, q.latitude, q.longitude))
    k = 0
    while k < 110:  # random points; the ones at sea find no images and drop out
        a, o = r.uniform(-40, 58), r.uniform(-125, 155)
        d = np.hypot(g.latitude - a, (g.longitude - o) * np.cos(np.radians(a)))
        if d.min() < 4:
            out.append(("random", g.country.values[int(np.argmin(d))], a, o))
            k += 1
    return out, th[["latitude", "longitude", "capacity_mw", "primary_fuel", "name"]]


def pick_scenes(lat, lon, nmax, seed, nodata=15):
    """tile whose centre is nearest, then clear dates spread over the seasons and years"""
    q = {
        "collections": ["sentinel-2-l2a"],
        "query": {"eo:cloud_cover": {"lt": 20}, "s2:nodata_pixel_percentage": {"lt": nodata}},
        "limit": 500,
        "datetime": "2019-01-01T00:00:00Z/2025-12-31T23:59:59Z",
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "fields": {
            "include": [
                "id",
                "properties.datetime",
                "properties.grid:code",
                "properties.proj:centroid",
                "properties.s2:processing_baseline",
                "properties.updated",
            ],
            "exclude": ["assets", "links", "geometry", "bbox"],
        },
    }
    F, b = [], q
    while b:
        j = json.loads(get(ES, b))
        F += j["features"]
        nx = [l for l in j.get("links", []) if l["rel"] == "next"]
        b = {**q, **nx[0]["body"]} if nx and nx[0].get("body") and len(F) < 3000 else None
    if len({f["properties"]["datetime"][:10] for f in F}) < nmax and nodata < 60:
        return pick_scenes(lat, lon, nmax, seed, 60)  # tiles cut by the edge of the satellite track
    if not F:
        return None, []
    T = {}
    for f in F:
        p = f["properties"]
        T.setdefault(p["grid:code"][5:], []).append(
            (
                p["datetime"][:10],
                float(p.get("s2:processing_baseline", 0) or 0),
                p.get("updated", ""),
                f["id"],
                p.get("proj:centroid"),
            )
        )
    ce = {t: next((x[4] for x in T[t] if x[4]), None) for t in T}
    tile = min(
        T,
        key=lambda t: (
            len({x[0] for x in T[t]}) < nmax,
            np.hypot(ce[t]["lat"] - lat, (ce[t]["lon"] - lon) * np.cos(np.radians(lat))) if ce[t] else 9,
        ),
    )
    D = {}
    for x in sorted(T[tile]):
        D[x[0]] = x[3]
    g = np.random.default_rng(seed)
    d = sorted(D, key=lambda s: (int(s[5:7]), g.random()))
    d = [d[i] for i in np.unique(np.linspace(0, len(d) - 1, min(nmax, len(d))).astype(int))]
    items = json.loads(get(ES, {"collections": ["sentinel-2-l2a"], "ids": [D[x] for x in d], "limit": 60}))["features"]
    R = []
    for f in items:
        p = f["properties"]
        if all(v in f["assets"] for v in L2.values()):
            R.append(
                dict(
                    tile=tile,
                    day=p["datetime"][:10].replace("-", ""),
                    href={**{b: f["assets"][a]["href"] for b, a in L2.items()}, "SCL": f["assets"]["scl"]["href"]},
                    offset=bool(p.get("earthsearch:boa_offset_applied")),
                    base=float(p.get("s2:processing_baseline", 0) or 0),
                    sun=p.get("view:sun_elevation"),
                )
            )
    return tile, sorted(R, key=lambda r: r["day"])


def s5_tile(gas, d, lat, lon, dst, crs):
    """one gas on one local day on the tile's 20 x 20 grid; negative values kept"""
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.warp import reproject, Resampling

    p, var, q = WG[gas]
    t0 = dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=13.5 - lon / 15 - 0.85)
    S, C, seen = np.zeros((NC, NC)), np.zeros((NC, NC)), set()
    m = 0.7
    mx = m / np.cos(np.radians(lat))
    for dd in sorted({(t0 + dt.timedelta(hours=h)).date() for h in (-1.7, 1.7)}):
        K = s5_keys(p, dd)
        KS = set(K)
        for k in sorted((k for k in K if k.endswith(var + "_4326.tif")), reverse=True):
            t = re.search(r"_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{5})_", k)
            if (
                not t
                or t[2] in seen
                or abs((dt.datetime.strptime(t[1], "%Y%m%dT%H%M%S") - t0).total_seconds()) > 1.7 * 3600
            ):
                continue
            seen.add(t[2])
            qk = re.sub(r"_PRODUCT_.*", "_PRODUCT_qa_value_4326.tif", k)
            if qk not in KS:
                continue
            A = []
            for kk in (k, qk):
                with rasterio.open("/vsicurl/" + S5 + kk) as f:
                    b = f.bounds
                    if lon + mx < b.left or lon - mx > b.right or lat + m < b.bottom or lat - m > b.top:
                        break
                    w = from_bounds(lon - mx, lat - m, lon + mx, lat + m, f.transform).round_offsets().round_lengths()
                    x = f.read(
                        1, window=w, boundless=True, fill_value=f.nodata if f.nodata is not None else np.nan
                    ).astype(np.float64)
                    A.append(
                        (
                            np.where((x == f.nodata) | ~np.isfinite(x) | (np.abs(x) > 1e30), np.nan, x),
                            f.window_transform(w),
                        )
                    )
                if not np.isfinite(A[-1][0]).any():
                    break
            if len(A) < 2:
                continue
            x, tr = A[0]
            Q = np.full(x.shape, np.nan)
            kw = dict(src_crs="EPSG:4326", src_nodata=np.nan, dst_nodata=np.nan)
            reproject(
                A[1][0],
                Q,
                src_transform=A[1][1],
                dst_transform=tr,
                dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
                **kw,
            )
            if np.nanmax(Q, initial=0) > 1.5:
                Q = Q / 100
            v = np.where(Q >= q, x, np.nan)
            z = np.full((NC, NC), np.nan)
            if not np.isfinite(v).any():
                continue
            reproject(v, z, src_transform=tr, dst_transform=dst, dst_crs=crs, resampling=Resampling.bilinear, **kw)
            f = np.isfinite(z)
            S[f] += z[f]
            C[f] += 1
    return np.where(C > 0, S / np.maximum(C, 1), np.nan)


def world_tile(job):
    os.environ.update(ENV)
    n, kind, country, lat0, lon0, nmax, out, th, stop, done = job
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    try:
        if time.time() > stop:
            return n, "time limit"
        tile, its = pick_scenes(lat0, lon0, nmax, n)
        if len(its) < 4:
            return n, f"only {len(its)} clear scenes"
        if tile in done:
            return n, "duplicate tile"
        idx = l1c_index(tile)
        its = [i for i in its if i["day"] in idx]
        er = []

        def one(i):
            try:
                return world_scene(i, idx[i["day"]])
            except Exception as e:
                er.append(repr(e)[:120])

        with ThreadPoolExecutor(5) as ex:
            R = list(ex.map(one, its))
        ok = [k for k, r in enumerate(R) if r is not None and np.isin(r[1], (4, 5, 6, 7)).mean() > 0.35]
        its, R = [its[k] for k in ok], [R[k] for k in ok]
        if len(R) < 4:
            return n, f"{len(R)} readable; {er[:1]}"
        tr, crs = R[0][2], R[0][3]
        x0, y0 = tr.c, tr.f
        dst, d80 = from_origin(x0, y0, 109800 / NC, 109800 / NC), from_origin(x0, y0, 109800 / 80, 109800 / 80)
        (lon,), (lat,) = transform(crs, "EPSG:4326", [x0 + 54900], [y0 - 54900])
        jobs = [
            (k, a, g, dt.datetime.strptime(i["day"], "%Y%m%d").date() + dt.timedelta(days=l + o))
            for k, i in enumerate(its)
            for a, l in enumerate(LEADS)
            for o in ((0,) if l == 0 else (-2, -1, 0, 1, 2))
            for g in range(3)
        ]
        S = np.zeros((len(its), 6, 3, NC, NC))
        C = np.zeros_like(S)
        with ThreadPoolExecutor(6) as ex:
            list(
                ex.map(
                    lambda pd_: s5_keys(*pd_),
                    {
                        (p, d + dt.timedelta(days=o))
                        for _, _, g, d in jobs
                        for p in [list(WG.values())[g][0]]
                        for o in {
                            (
                                (
                                    dt.datetime(d.year, d.month, d.day) + dt.timedelta(hours=13.5 - lon / 15 - 0.85 + h)
                                ).date()
                                - d
                            ).days
                            for h in (-1.7, 1.7)
                        }
                    },
                )
            )

        def lab(j):
            try:
                return s5_tile(GN[j[2]], j[3], lat, lon, dst, crs)
            except Exception as e:
                er.append(repr(e)[:120])

        GN = list(WG)
        with ThreadPoolExecutor(28) as ex:
            for j, z in zip(jobs, ex.map(lab, jobs)):
                if z is not None:
                    f = np.isfinite(z)
                    S[j[0], j[1], j[2]][f] += z[f]
                    C[j[0], j[1], j[2]][f] += 1

        def em(i):
            try:
                return modis_tile(i["day"], lat, lon, d80, crs)
            except Exception as e:
                er.append("modis " + repr(e)[:120])
                return np.full((3, 80, 80), np.nan, np.float16)

        with ThreadPoolExecutor(6) as ex:
            E = list(ex.map(em, its))
        P = np.zeros((NC, NC), np.float32)
        near = th[(np.abs(th.latitude - lat) < 1) & (np.abs(th.longitude - lon) < 2)]
        if len(near):
            px, py = transform("EPSG:4326", crs, near.longitude.tolist(), near.latitude.tolist())
            for a, b, mw in zip(px, py, near.capacity_mw):
                c, r = int((a - x0) // 5490), int((y0 - b) // 5490)
                if 0 <= r < NC and 0 <= c < NC:
                    P[r, c] += mw
        np.savez_compressed(
            f"{out}/w_{tile}.npz",
            X=np.stack([r[0] for r in R]),
            scl=np.stack([r[1] for r in R]),
            Y=np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float32),
            n=C.astype(np.uint8),
            E=np.stack(E),
            P=P,
            day=np.array([int(i["day"]) for i in its]),
            sun=np.array([i["sun"] or np.nan for i in its], np.float32),
            lat=lat,
            lon=lon,
            kind=kind,
            country=country,
            bands=WB,
            leads=LEADS,
        )
        return n, dict(
            tile=tile,
            kind=kind,
            country=country,
            lat=round(lat, 2),
            lon=round(lon, 2),
            scenes=len(R),
            plant_mw=float(P.sum()),
            errors=len(er),
            first_error=er[:1],
            **{f"{g}_valid": round(float((C[:, :, i] > 0).mean()), 2) for i, g in enumerate(WG)},
            **{
                f"{g}_med": (
                    float(np.nanmedian(np.where(C[:, 0, i] > 0, S[:, 0, i], np.nan))) if C[:, 0, i].any() else None
                )
                for i, g in enumerate(WG)
            },
        )
    except Exception as e:
        import traceback

        return n, traceback.format_exc()[-500:]


def world_main(out, shard, shards, nmax, hours, limit=None):
    import pandas as pd
    from concurrent.futures import as_completed

    t0 = time.time()
    pl, th = places()
    o = np.random.default_rng(1).permutation(np.arange(16, len(pl)))
    o = np.r_[np.arange(16), o]
    mine = [int(k) for k in o[shard::shards]] if not limit else [0, 2] + [int(k) for k in o[16 : 16 + limit]]
    log(len(pl), "places,", len(mine), "in this shard,", len({p[1] for p in pl}), "countries")
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(
            as_completed([ex.submit(world_tile, (n, *pl[n], nmax, out, th, t0 + hours * 3600, ())) for n in mine])
        ):
            n, r = f.result()
            log(k + 1, pl[n][:2], r)
            rows += [dict(place=n, **r)] if isinstance(r, dict) else []
            pd.DataFrame(rows).to_csv(f"{out}/world_index_{shard}.csv", index=False)
    log("done", len(rows), "tiles", sum(r["scenes"] for r in rows), "scenes")
