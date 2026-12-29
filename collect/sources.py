"""Reads the public archives, no login needed: Sentinel-2 surface reflectance (Element84 on AWS), raw Sentinel-2 (Google),
Sentinel-5P (MEEO on AWS), MODIS emissivity (Planetary Computer)."""

import datetime as dt
import json
import re
import time
import urllib.parse
import urllib.request

import numpy as np

log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ES = "https://earth-search.aws.element84.com/v1/search"
GCS = "https://storage.googleapis.com/"
BK = "gcp-public-data-sentinel-2"
S5 = "https://meeo-s5p.s3.amazonaws.com/"
L2 = dict(
    B1="coastal",
    B2="blue",
    B3="green",
    B4="red",
    B5="rededge1",
    B6="rededge2",
    B7="rededge3",
    B8="nir",
    B8A="nir08",
    B9="nir09",
    B11="swir16",
    B12="swir22",
)
ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="1",
    GDAL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    GDAL_CACHEMAX="256",
    VSI_CACHE="FALSE",
    GDAL_HTTP_TIMEOUT="60",
)


def get(u, data=None, tries=6):
    for k in range(tries):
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
            time.sleep(2 ** min(k, 4))
    raise err


def l1c_index(tile):
    """day -> newest raw product folder of one tile"""
    S, tok = {}, ""
    while True:
        j = json.loads(
            get(
                f"{GCS}storage/v1/b/{BK}/o?prefix=tiles/{int(tile[:-3])}/{tile[-3]}/{tile[-2:]}/&delimiter=/&maxResults=1000"
                + (f"&pageToken={urllib.parse.quote(tok)}" if tok else "")
            )
        )
        for p in j.get("prefixes", []):
            m = re.search(r"MSIL1C_(\d{8})T\d+_N(\d{4})_R(\d{3})", p)
            if m and (m[1] not in S or m[2] > S[m[1]][1]):
                S[m[1]] = (p, m[2], int(m[3]))
        tok = j.get("nextPageToken", "")
        if not tok:
            return S


LEADS = [0, 5, 15, 30, 60, 120]
WG = dict(
    NO2=("NO2___", "nitrogendioxide_tropospheric_column", 0.7),
    SO2=("SO2___", "sulfurdioxide_total_vertical_column", 0.5),
    CO=("CO____", "carbonmonoxide_total_column", 0.5),
)
PX_, NC = 320, 20
WB = list(L2) + ["T1", "T9", "T10"]
_ls = {}


def s5_keys(p, d):
    if (p, d) not in _ls:
        k = []
        for src in ("RPRO", "OFFL"):
            k = [
                x
                for x in re.findall(
                    r"<Key>([^<]*\.tif)</Key>",
                    get(f"{S5}?list-type=2&max-keys=1000&prefix=COGT/{src}/L2__{p}/{d:%Y/%m/%d}/").decode(),
                )
            ]
            if k:
                break
        _ls[(p, d)] = k
    return _ls[(p, d)]


_tk = [None, 0]


def modis_tile(day, lat, lon, dst80, crs):
    """emissivity at 8.6, 11 and 12 um of the 8-day period holding that day, 80 x 80 pixels"""
    from rasterio.io import MemoryFile
    from rasterio.warp import reproject, Resampling

    if time.time() - _tk[1] > 1200:
        _tk[:] = [
            json.loads(get("https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"))[
                "token"
            ],
            time.time(),
        ]
    d = dt.date(int(day[:4]), int(day[4:6]), int(day[6:]))
    c = 0.5 / np.cos(np.radians(lat))
    F = json.loads(
        get(
            "https://planetarycomputer.microsoft.com/api/stac/v1/search",
            {
                "collections": ["modis-21A2-061"],
                "bbox": [lon - c, lat - 0.5, lon + c, lat + 0.5],
                "datetime": f"{d}T00:00:00Z/{d}T23:59:59Z",
                "limit": 20,
            },
        )
    )["features"]
    S, C = np.zeros((3, 80, 80)), np.zeros((3, 80, 80))
    for f in F:
        for i, v in enumerate(("Emis_29", "Emis_31", "Emis_32")):
            with MemoryFile(get(f["assets"][v]["href"] + "?" + _tk[0])) as mf, mf.open() as s:
                x = s.read(1).astype(np.float32)
                x = np.where((x > 0) & (x < 255), x * 0.002 + 0.49, np.nan)
                z = np.full((80, 80), np.nan, np.float32)
                reproject(
                    x,
                    z,
                    src_transform=s.transform,
                    src_crs=s.crs,
                    dst_transform=dst80,
                    dst_crs=crs,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            k = np.isfinite(z)
            S[i][k] += z[k]
            C[i][k] += 1
    return np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float16)


def world_scene(it, l1):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.io import MemoryFile

    X = np.zeros((len(WB), PX_, PX_), np.uint16)
    with rasterio.open("/vsicurl/" + it["href"]["SCL"]) as f:
        scl = f.read(1, out_shape=(PX_, PX_), resampling=Resampling.nearest)
        tr, crs = f.transform, f.crs
    for i, b in enumerate(L2):
        with rasterio.open("/vsicurl/" + it["href"][b]) as f:
            x = f.read(1, out_shape=(PX_, PX_), resampling=Resampling.average).astype(np.float32)
        X[i] = np.where(x > 0, np.clip(x - (1000 if it["base"] >= 4 and not it["offset"] else 0), 1, 30000), 0)
    j = json.loads(
        get(
            f"{GCS}storage/v1/b/{BK}/o?prefix={urllib.parse.quote(l1[0] + 'GRANULE/')}&maxResults=400&fields=items(name)"
        )
    )
    nm = {n["name"][-7:-4]: n["name"] for n in j["items"] if n["name"].endswith(".jp2") and "IMG_DATA" in n["name"]}
    for i, k in ((12, "B01"), (13, "B09"), (14, "B10")):
        with MemoryFile(get(GCS + BK + "/" + urllib.parse.quote(nm[k]))) as mf, mf.open() as f:
            x = f.read(1, out_shape=(PX_, PX_), resampling=Resampling.average).astype(np.float32)
        X[i] = np.where(x > 0, np.clip(x - (1000 if int(l1[1]) >= 400 else 0), 1, 30000), 0)
    return X, scl.astype(np.uint8), tr, crs


def history_items(tile, nmax):
    """clear dates of one tile, spread evenly over time"""
    b = q = {
        "collections": ["sentinel-2-l2a"],
        "query": {"grid:code": {"eq": "MGRS-" + tile}, "eo:cloud_cover": {"lt": 20}},
        "limit": 60,
        "datetime": "2018-01-01T00:00:00Z/2026-11-30T23:59:59Z",
    }
    D = {}
    while b:
        j = json.loads(get(ES, b))
        nx = [l for l in j.get("links", []) if l["rel"] == "next"]
        for f in j["features"]:
            p = f["properties"]
            r = (float(p.get("s2:processing_baseline", 0) or 0), p.get("updated", ""))
            d = p["datetime"][:10].replace("-", "")
            a = f["assets"]
            if (
                all(v in a and a[v]["href"].startswith("http") for v in [*L2.values(), "scl"])
                and p.get("s2:nodata_pixel_percentage", 0) < 60
                and (d not in D or r > D[d][0])
            ):
                D[d] = (
                    r,
                    dict(
                        day=d,
                        href={**{k: a[v]["href"] for k, v in L2.items()}, "SCL": a["scl"]["href"]},
                        offset=bool(p.get("earthsearch:boa_offset_applied")),
                        base=r[0],
                        sun=p.get("view:sun_elevation"),
                    ),
                )
        b = {**q, **nx[0]["body"]} if nx and nx[0].get("body") and j["features"] else None
    return thin([D[d][1] for d in sorted(D)], nmax)


def thin(v, nmax):
    return [v[i] for i in np.unique(np.linspace(0, len(v) - 1, min(nmax, len(v))).astype(int))] if v else []
