"""Sentinel-5P NO2, SO2 and CO for every day and place, on 5.5 km cells. LABELS (and Model 2's input), never an input of Model 1.
Quality limits as recommended, reprocessed files before offline ones, negative values kept."""

import datetime as dt
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from sources import *
from images import more_places, tiles


def places_grid(F):
    from pyproj import Transformer
    from rasterio.transform import from_origin

    P = []
    for t, f in F.items():
        z = np.load(f)
        ep = (32700 if t[-3] < "N" else 32600) + int(t[:-3])
        x, y = Transformer.from_crs("EPSG:4326", ep, always_xy=True).transform(float(z["lon"]), float(z["lat"]))
        x0, y0 = round((x - 54900) / 10) * 10, round((y + 54900) / 10) * 10
        P.append((float(z["lat"]), float(z["lon"]), from_origin(x0, y0, 5490, 5490), f"EPSG:{ep}"))
    return P


def local_day(t, lon):
    """local day whose overpass is within 1.7 h of a pass that started at t, else None"""
    q = t - dt.timedelta(hours=13.5 - lon / 15 - 0.85)
    d = (q + dt.timedelta(hours=12)).date()
    return d if abs((q - dt.datetime(d.year, d.month, d.day)).total_seconds()) <= 1.7 * 3600 else None


def one_pass(a):
    """one gas of one satellite pass at all places near it"""
    import rasterio
    from rasterio.windows import from_bounds
    from rasterio.warp import reproject, Resampling

    gi, k, qk, W = a
    q = list(WG.values())[gi][2]
    R = []
    with rasterio.open("/vsicurl/" + S5 + k) as f, rasterio.open("/vsicurl/" + S5 + qk) as fq:
        for n, d, lat, lon, dst, crs in W:
            m = 0.7
            mx = m / np.cos(np.radians(lat))
            A = []
            for s in (f, fq):
                b = s.bounds
                if lon + mx < b.left or lon - mx > b.right or lat + m < b.bottom or lat - m > b.top:
                    break
                w = from_bounds(lon - mx, lat - m, lon + mx, lat + m, s.transform).round_offsets().round_lengths()
                x = s.read(1, window=w, boundless=True, fill_value=s.nodata if s.nodata is not None else np.nan).astype(
                    np.float64
                )
                A.append(
                    (np.where((x == s.nodata) | ~np.isfinite(x) | (np.abs(x) > 1e30), np.nan, x), s.window_transform(w))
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
            if np.isfinite(z).any():
                R.append((n, d, gi, (z * [1e6, 1e6, 1e3][gi]).astype(np.float32)))
    return R


def label_day(job):
    os.environ.update(ENV)
    day, P = job
    er, A = [], []
    for gi, (p, var, _) in enumerate(WG.values()):
        try:
            K = s5_keys(p, day)
        except Exception as e:
            er.append(f"list {day} {p} " + repr(e)[:80])
            continue
        KS, seen = set(K), set()
        for k in sorted((k for k in K if k.endswith(var + "_4326.tif")), reverse=True):
            t = re.search(r"_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{5})_", k)
            if not t or t[2] in seen:
                continue
            seen.add(t[2])
            qk = re.sub(r"_PRODUCT_.*", "_PRODUCT_qa_value_4326.tif", k)
            ts = dt.datetime.strptime(t[1], "%Y%m%dT%H%M%S")
            W = [(n, d, *q) for n, q in enumerate(P) if (d := local_day(ts, q[1]))]
            if qk in KS and W:
                A.append((gi, k, qk, W))

    def safe(a):
        for i in range(3):
            try:
                return one_pass(a)
            except Exception as e:
                err = repr(e)[:100]
                time.sleep(1 + i)
        er.append(f"{day} {err}")
        return []

    with ThreadPoolExecutor(28) as ex:
        R = [r for q in ex.map(safe, A) for r in q]
    return day, R, er


def labels_main(out, shard, shards, hours, days=None, first=dt.date(2018, 5, 1), last=dt.date(2026, 12, 14)):
    """daily means as float16 + number of passes; a pass can belong to the day before or after, so parts overlap by a day and are joined by weight"""
    from concurrent.futures import as_completed

    t0 = time.time()
    F = tiles()
    P = places_grid(F)
    A = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    c = np.linspace(0, len(A), shards + 1).astype(int)
    D = days or A[c[shard] : c[shard + 1]]
    a0 = min(D) - dt.timedelta(days=1)
    nd = (max(D) - a0).days + 2
    S = np.zeros((nd, len(P), 3, NC, NC), np.float32)
    C = np.zeros(S.shape, np.uint8)
    er, done = [], []
    log(
        len(P),
        "places,",
        len(D),
        "days, first",
        D[0],
        "last",
        D[-1],
        "| memory of the arrays",
        round((S.nbytes + C.nbytes) / 1e9, 1),
        "GB",
    )
    with ProcessPoolExecutor(4) as ex:
        Q = list(D)
        fu = {}
        while Q or fu:
            while Q and len(fu) < 6 and time.time() - t0 < hours * 3600:
                d = Q.pop(0)
                fu[ex.submit(label_day, (d, P))] = d
            if not fu:
                break
            f = next(as_completed(list(fu)))
            fu.pop(f)
            d, R, e = f.result()
            er += e
            done.append(d)
            for n, ld, g, z in R:
                i = (ld - a0).days
                k = np.isfinite(z)
                S[i, n, g][k] += z[k]
                C[i, n, g][k] += 1
            if len(done) in (1, 5) or len(done) % 50 == 0:
                log(
                    len(done),
                    "days",
                    round((time.time() - t0) / len(done), 1),
                    "s a day; failed passes",
                    len(er),
                    er[-1:],
                )
    M = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float16)
    np.savez_compressed(
        f"{out}/labels_{shard}.npz", M=M, C=C, first=str(a0), tiles=list(F), days_read=[str(d) for d in done]
    )
    log(
        "done",
        len(done),
        "of",
        len(D),
        "days; failed passes",
        len(er),
        er[:3],
        round((time.time() - t0) / 60, 1),
        "min; filled",
        [round(float((C[1:-1, :, g] > 0).mean()), 2) for g in range(3)],
    )
    if days:
        for n, (t, f) in enumerate(F.items()):
            z = np.load(f)
            for k, d in enumerate(z["day"]):
                d = dt.datetime.strptime(str(d), "%Y%m%d").date()
                if d not in days:
                    continue
                y = z["Y"][k, 0] * np.array([1e6, 1e6, 1e3])[:, None, None]
                m = M[(d - a0).days, n]
                o = np.isfinite(y) & np.isfinite(m)
                log(
                    "CHECK",
                    t,
                    d,
                    "cells old/new",
                    int(np.isfinite(y).sum()),
                    int(np.isfinite(m).sum()),
                    "largest difference per gas",
                    [round(float(np.abs(y[g] - m[g])[o[g]].max()), 3) if o[g].any() else None for g in range(3)],
                )


def more_labels(
    out, shard, shards, hours, days=None, compare=None, first=dt.date(2018, 5, 1), last=dt.date(2026, 12, 14)
):
    """every S5P day for all new places. The day range is cut into blocks of 60 days that are written as they finish, so a stopped run loses nothing and memory stays small"""
    from concurrent.futures import as_completed
    from rasterio.transform import from_origin

    t0 = time.time()
    P = more_places()
    names = sorted(P)
    if compare:
        names = compare
    G = [
        (P[t]["lat"], P[t]["lon"], from_origin(P[t]["x0"], P[t]["y0"], 5490, 5490), f"EPSG:{P[t]['epsg']}")
        for t in names
    ]
    A = days or [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    c = np.linspace(0, len(A), shards + 1).astype(int)
    A = A[c[shard] : c[shard + 1]]
    er, nd = [], 0
    log(len(names), "places,", len(A), "days, first", A[0], "last", A[-1])
    with ProcessPoolExecutor(4) as ex:
        for b in range(0, len(A), 60):
            D = A[b : b + 60]
            a0 = D[0] - dt.timedelta(days=1)
            S = np.zeros(((D[-1] - a0).days + 2, len(names), 3, NC, NC), np.float32)
            C = np.zeros(S.shape, np.uint8)
            ok = []
            Q = list(D)
            fu = {}
            while Q or fu:
                while Q and len(fu) < 5 and time.time() - t0 < hours * 3600:
                    d = Q.pop(0)
                    fu[ex.submit(label_day, (d, G))] = d
                if not fu:
                    break
                f = next(as_completed(list(fu)))
                fu.pop(f)
                d, R, e = f.result()
                er += e
                ok.append(d)
                nd += 1
                for n, ld, g, z in R:
                    i = (ld - a0).days
                    k = np.isfinite(z)
                    S[i, n, g][k] += z[k]
                    C[i, n, g][k] += 1
                if nd in (1, 3, 10) or nd % 40 == 0:
                    log(nd, "days", round((time.time() - t0) / nd, 1), "s a day; failed passes", len(er), er[-1:])
            if ok:
                np.savez_compressed(
                    f"{out}/more_labels_{D[0]:%Y%m%d}.npz",
                    M=np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float16),
                    C=C,
                    first=str(a0),
                    tiles=names,
                    days_read=[str(d) for d in sorted(ok)],
                )
                fill = [round(float((C[1:-1, :, g] > 0).mean()), 2) for g in range(3)]
                log("written", D[0], "days", len(ok), "of", len(D), "filled", fill)
            del S, C
            if time.time() - t0 > hours * 3600:
                break
    log("done", nd, "of", len(A), "days; failed passes", len(er), er[:3], round((time.time() - t0) / 60, 1), "min")
