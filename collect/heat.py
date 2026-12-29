"""MODIS emissivity, refilled where the image jobs were refused by the server. The final models do NOT read these files;
they are only here because the packed data set contains them."""

import threading
import datetime as dt
import glob
import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sources import *

SEARCH = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"
_wait, _lock, _tok = [0.0], threading.Lock(), [None, 0.0]


def period(day):
    d = dt.date(int(str(day)[:4]), int(str(day)[4:6]), int(str(day)[6:]))
    return d.year, (d.timetuple().tm_yday - 1) // 8


def polite(u, data=None, tries=8):
    """one request; a refusal pauses every thread, so the server gets a rest"""
    for k in range(tries):
        time.sleep(max(0, _wait[0] - time.time()))
        try:
            return urllib.request.urlopen(
                urllib.request.Request(
                    u,
                    data=json.dumps(data).encode() if data else None,
                    headers={"Content-Type": "application/json"} if data else {},
                ),
                timeout=90,
            ).read()
        except Exception as e:
            err = e
            s = min(120, 5 * 2**k)
            if getattr(e, "code", 0) in (429, 503):
                _wait[0] = max(_wait[0], time.time() + s)
            else:
                time.sleep(min(s, 20))
    raise err


def token():
    with _lock:
        if time.time() - _tok[1] > 1200:
            _tok[:] = [json.loads(polite(TOKEN))["token"], time.time()]
        return _tok[0]


def catalogue(lat, lon):
    """{(year, 8-day number): [three links, ...]} for all years"""
    c = 0.5 / np.cos(np.radians(lat))
    b = {
        "collections": ["modis-21A2-061"],
        "bbox": [lon - c, lat - 0.5, lon + c, lat + 0.5],
        "datetime": "2018-01-01T00:00:00Z/2026-12-01T00:00:00Z",
        "limit": 500,
        "fields": {
            "include": ["id"] + [f"assets.Emis_{i}.href" for i in (29, 31, 32)],
            "exclude": ["links", "geometry"],
        },
    }
    o = {}
    while b:
        r = json.loads(polite(SEARCH, b))
        for f in r["features"]:
            if not all(f"Emis_{i}" in f["assets"] for i in (29, 31, 32)):
                continue  # a few entries have no thermal files
            y, j = re.search(r"\.A(\d{4})(\d{3})\.", f["id"]).groups()
            o.setdefault((int(y), (int(j) - 1) // 8), {})[f["id"]] = [
                f["assets"][f"Emis_{i}"]["href"] for i in (29, 31, 32)
            ]
        b = next((l["body"] for l in r["links"] if l["rel"] == "next"), None)
    return {k: list(v.values()) for k, v in o.items()}


def emissivity(links, x0, y0, epsg):
    """same sums as world_extract.modis_tile, stored as series_images.em stores them"""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling

    S, C, T, crs = (
        np.zeros((3, 80, 80)),
        np.zeros((3, 80, 80)),
        from_origin(x0, y0, 109800 / 80, 109800 / 80),
        f"EPSG:{epsg}",
    )
    for f in links:
        for i, u in enumerate(f):
            with MemoryFile(polite(u + "?" + token())) as mf, mf.open() as s:
                x = s.read(1).astype(np.float32)
                x = np.where((x > 0) & (x < 255), x * 0.002 + 0.49, np.nan)
                z = np.full((80, 80), np.nan, np.float32)
                reproject(
                    x,
                    z,
                    src_transform=s.transform,
                    src_crs=s.crs,
                    dst_transform=T,
                    dst_crs=crs,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            k = np.isfinite(z)
            S[i][k] += z[k]
            C[i][k] += 1
    e = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float16).astype(np.float32)
    return np.where(np.isfinite(e), np.clip(np.round((e - 0.49) / 0.002), 1, 255), 0).astype(np.uint8)


def refill(E, day, get_period, have=()):
    """E dates x 3 x 80 x 80; get_period(p) gives 3 x 80 x 80 or raises. Only dates that are all zero are asked for. Returns E, periods that failed"""
    E = E.copy()
    G = {}
    for k, d in enumerate(day):
        if not E[k].any() and period(d) not in have:
            G.setdefault(period(d), []).append(k)
    bad = []
    for p, K in G.items():
        try:
            E[K] = get_period(p)
        except Exception as e:
            bad.append((p, repr(e)[:100]))
    return E, bad


def modis_main(out, shard, hours, threads=10):
    t0 = time.time()
    stop = t0 + hours * 3600
    F = {os.path.basename(f)[2:-4]: f for f in sorted(glob.glob("/kaggle/input/**/i_*.npz", recursive=True))}
    T = sorted(F)
    assert len(T) >= 120, len(T)
    Z = {}
    for t in T:
        z = np.load(F[t])
        Z[t] = dict(
            E=z["E"],
            day=z["day"],
            lat=float(z["lat"]),
            lon=float(z["lon"]),
            g=(float(z["x0"]), float(z["y0"]), int(z["epsg"])),
        )
    log(
        len(T),
        "places; dates with thermal data before:",
        round(np.mean([e.any() for z in Z.values() for e in z["E"]]), 3),
    )
    CAT = {}

    def cat(t):
        if t not in CAT:
            CAT[t] = catalogue(Z[t]["lat"], Z[t]["lon"])
        return CAT[t]

    n = 0
    for t in T[:: max(1, len(T) // 6)]:  # the check: dates that arrived the first time
        z = Z[t]
        K = [k for k in range(len(z["day"])) if z["E"][k].any()][::25][:3]
        for k in K:
            assert np.array_equal(emissivity(cat(t).get(period(z["day"][k]), []), *z["g"]), z["E"][k]), (
                t,
                int(z["day"][k]),
            )
            n += 1
    log("CHECK", n, "dates downloaded again: identical")
    assert n >= 8
    left = list(T)
    for pas in range(4):

        def one(t):
            z = Z[t]
            if time.time() > stop:
                return t, ["time limit"]
            try:
                C = cat(t)
                z["E"], bad = refill(
                    z["E"], z["day"], lambda p: emissivity(C.get(p, []), *z["g"]), z.setdefault("have", set())
                )
            except Exception as e:
                return t, [repr(e)[:100]]
            z["have"] |= {period(d) for d in z["day"]} - {p for p, _ in bad}
            return t, bad

        with ThreadPoolExecutor(max(2, threads // (pas + 1))) as ex:
            R = list(ex.map(one, left))
        left = [t for t, b in R if b]
        log(
            "pass",
            pas + 1,
            "places not complete:",
            len(left),
            [b[0] for _, b in R if b][:2],
            round((time.time() - t0) / 60, 1),
            "min",
        )
        if not left or time.time() > stop:
            break
        time.sleep(60)
    for t, z in Z.items():
        np.savez_compressed(
            f"{out}/e_{t}.npz",
            E=z["E"],
            day=z["day"],
            open=np.array(
                [period(d) not in z.get("have", set()) and not z["E"][k].any() for k, d in enumerate(z["day"])]
            ),
        )
    log(
        "done",
        len(Z),
        "places; dates with thermal data after:",
        round(np.mean([e.any() for z in Z.values() for e in z["E"]]), 3),
        "| still not downloaded:",
        sum(
            int((period(d) not in z.get("have", set())) and not z["E"][k].any())
            for z in Z.values()
            for k, d in enumerate(z["day"])
        ),
        "| places with none (sea):",
        sum(not z["E"].any() for z in Z.values()),
        round((time.time() - t0) / 60, 1),
        "min",
    )


def modis_again(out):
    """second try for the few places the first refill could not finish"""
    G = lambda p: {
        os.path.basename(f)[2:-4]: f for f in sorted(glob.glob(f"/kaggle/input/**/{p}_*.npz", recursive=True))
    }
    I, R, bad = G("i"), G("e"), 0
    T = [t for t in R if np.load(R[t])["open"].any()]
    log(len(R), "refilled places, to do again:", T)
    for t in T:
        z, e = np.load(I[t]), np.load(R[t])
        g = (float(z["x0"]), float(z["y0"]), int(z["epsg"]))
        C = catalogue(float(z["lat"]), float(z["lon"]))
        K = np.where(e["open"])[0]
        P = sorted({period(e["day"][k]) for k in K})
        er = []

        def one(p):
            try:
                return p, emissivity(C.get(p, []), *g)
            except Exception as x:
                er.append((p, repr(x)[:100]))
                return p, None

        with ThreadPoolExecutor(6) as ex:
            N = dict(ex.map(one, P))
        E, o = e["E"].copy(), e["open"].copy()
        for k in K:
            v = N[period(e["day"][k])]
            if v is not None:
                E[k] = v
                o[k] = False
        bad += int(o.sum())
        np.savez_compressed(f"{out}/e_{t}.npz", E=E, day=e["day"], open=o)
        log(
            t,
            "dates tried",
            len(K),
            "with thermal data now",
            int(E[K].any((1, 2, 3)).sum()),
            "still not downloaded",
            int(o.sum()),
            er[:2],
        )
    log("done; still not downloaded:", bad)
