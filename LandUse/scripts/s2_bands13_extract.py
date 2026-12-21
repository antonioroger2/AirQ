#!/usr/bin/env python3
"""s2_bands13_extract.py - same-day pairs of ALL 13 Sentinel-2 bands and the Sentinel-5P gases, one row per 5 km cell and overpass.
Sentinel-2: 12 bands from Level-2A (B1..B9, B8A, B11, B12; read at ~320 m) with its cloud classes, aerosol and water vapour; B1, B9, B10 from raw Level-1C
            (B10 exists only there; raw B1 still holds the full gas and haze signal).
Labels    : Sentinel-5P NO2, SO2 and CO of the SAME day, negative values KEPT (our older SO2 had them cut to zero), RPRO where it exists, else OFFL.
Extra     : ultraviolet aerosol index (Sentinel-5P 340/380 nm) and MODIS emissivity at 8.6 um (band 29, inside an SO2 absorption band), 11 and 12 um.
No weather data. Public sources, no login."""
import os, re, sys, time, json, datetime as dt, urllib.request, urllib.parse, numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
ES = "https://earth-search.aws.element84.com/v1/search"; GCS = "https://storage.googleapis.com/"; BK = "gcp-public-data-sentinel-2"; S5 = "https://meeo-s5p.s3.amazonaws.com/"
BBOX = (76.2, 8.0, 80.4, 13.6); L2 = dict(B1="coastal", B2="blue", B3="green", B4="red", B5="rededge1", B6="rededge2", B7="rededge3", B8="nir", B8A="nir08", B9="nir09", B11="swir16", B12="swir22")
SMOKE = False
COLS = list(L2) + ["AOT", "WVP", "T1", "T9", "T10"]; STD = ["B2", "B4", "B8", "B11", "T1"]; SH = 343
GAS = dict(NO2=("NO2___", "nitrogendioxide_tropospheric_column", .7), SO2=("SO2___", "sulfurdioxide_total_vertical_column", .5), CO=("CO____", "carbonmonoxide_total_column", .5),
           AI340=("AER_AI", "aerosol_index_340_380", .5))
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", GDAL_NUM_THREADS="1", OMP_NUM_THREADS="1", GDAL_CACHEMAX="256", VSI_CACHE="FALSE", GDAL_HTTP_TIMEOUT="60")

def get(u, data=None, tries=6):
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, data=json.dumps(data).encode() if data else None, headers={"Content-Type": "application/json"} if data else {}), timeout=90).read()
        except Exception as e: err = e; time.sleep(2 ** min(k, 4))
    raise err

def grid(ref):
    import rasterio
    with rasterio.open(ref) as s: return (s.transform.a, s.transform.c, s.transform.e, s.transform.f), s.height, s.width

def cell_of(lon, lat, tf, H, W):
    a, c, e, f = tf; ci = np.floor((lon - c) / a).astype(int); ri = np.floor((lat - f) / e).astype(int); return np.where((ri >= 0) & (ri < H) & (ci >= 0) & (ci < W), ri * W + ci, -1)

def cellstats(x, cell, ok, N, std=False):
    """mean (and std) of x per cell over the pixels in ok"""
    c = cell[ok]; v = x[ok].astype(np.float64); n = np.bincount(c, minlength=N); m = np.bincount(c, v, N) / np.maximum(n, 1); m[n == 0] = np.nan
    return (m, np.sqrt(np.maximum(np.bincount(c, v * v, N) / np.maximum(n, 1) - m * m, 0))) if std else m

def catalogue(span, cloud):
    """one newest scene per tile and day"""
    best = {}; y0, y1 = span; months = [(y, m) for y in range(int(y0[:4]), int(y1[:4]) + 1) for m in range(1, 13) if y0[:7] <= f"{y}-{m:02d}" <= y1[:7]]
    def q(ym):
        y, m = ym; end = (dt.date(y + m // 12, m % 12 + 1, 1) - dt.timedelta(days=1)).isoformat(); F = []; b = {"collections": ["sentinel-2-l2a"], "bbox": BBOX, "limit": 60, "datetime": f"{y}-{m:02d}-01T00:00:00Z/{end}T23:59:59Z", "query": {"eo:cloud_cover": {"lt": cloud}, "s2:nodata_pixel_percentage": {"lt": 90}}}
        while b:
            j = json.loads(get(ES, b)); F += j["features"]; nx = [l for l in j.get("links", []) if l["rel"] == "next"]; b = {**b, **nx[0]["body"]} if nx and nx[0].get("body") else None
        return F
    with ThreadPoolExecutor(6) as ex:
        for F in ex.map(q, months):
            for f in F:
                p = f["properties"]; k = (p["grid:code"][5:], p["datetime"][:10].replace("-", "")); r = (float(p.get("s2:processing_baseline", "0") or 0), p.get("updated", ""))
                if all(v in f["assets"] for v in L2.values()) and (k not in best or r > best[k][0]):
                    best[k] = (r, dict(tile=k[0], day=k[1], href={b: f["assets"][a]["href"] for b, a in {**L2, "AOT": "aot", "WVP": "wvp", "SCL": "scl"}.items() if a in f["assets"]}, offset=bool(p.get("earthsearch:boa_offset_applied")), base=r[0], sun=p.get("view:sun_elevation"), vza=p.get("view:incidence_angle"), vaz=p.get("view:azimuth"), saz=p.get("view:sun_azimuth")))
    return [best[k][1] for k in sorted(best)]

def l1c_index(tile):
    """day -> newest raw product folder of one tile"""
    S, tok = {}, ""
    while True:
        j = json.loads(get(f"{GCS}storage/v1/b/{BK}/o?prefix=tiles/{int(tile[:-3])}/{tile[-3]}/{tile[-2:]}/&delimiter=/&maxResults=1000" + (f"&pageToken={urllib.parse.quote(tok)}" if tok else "")))
        for p in j.get("prefixes", []):
            m = re.search(r"MSIL1C_(\d{8})T\d+_N(\d{4})_R(\d{3})", p)
            if m and (m[1] not in S or m[2] > S[m[1]][1]): S[m[1]] = (p, m[2], int(m[3]))
        tok = j.get("nextPageToken", "")
        if not tok: return S

_g = {}
def tilegrid(tile, tr, crs, tf, H, W):
    if tile not in _g:
        from pyproj import Transformer
        x = tr.c + (np.arange(SH) + .5) * 109800 / SH; y = tr.f - (np.arange(SH) + .5) * 109800 / SH; xx, yy = np.meshgrid(x, y); lo, la = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xx, yy); _g[tile] = cell_of(lo, la, tf, H, W)
    return _g[tile]

def scene(it, l1, tf, H, W):
    import rasterio
    from rasterio.enums import Resampling
    try:
        B = {}
        with rasterio.open("/vsicurl/" + it["href"]["SCL"]) as f: scl = f.read(1, out_shape=(SH, SH), resampling=Resampling.nearest); cell = tilegrid(it["tile"], f.transform, f.crs, tf, H, W)
        good = np.isin(scl, (4, 5, 6, 7)) & (cell >= 0)
        if good.sum() < 200: return None
        for b, h in it["href"].items():
            if b == "SCL": continue
            with rasterio.open("/vsicurl/" + h) as f: x = f.read(1, out_shape=(SH, SH), resampling=Resampling.average).astype(np.float32)
            if b in ("AOT", "WVP"): B[b] = x / 1000
            else: good &= x > 0; B[b] = (x - (1000 if it["base"] >= 4 and not it["offset"] else 0)) / 10000
        if l1:
            j = json.loads(get(f"{GCS}storage/v1/b/{BK}/o?prefix={urllib.parse.quote(l1[0] + 'GRANULE/')}&maxResults=400&fields=items(name)")); nm = {n["name"][-7:-4]: n["name"] for n in j["items"] if n["name"].endswith(".jp2") and "IMG_DATA" in n["name"]}
            from rasterio.io import MemoryFile
            for b, k in (("T1", "B01"), ("T9", "B09"), ("T10", "B10")):
                with MemoryFile(get(GCS + BK + "/" + urllib.parse.quote(nm[k]))) as mf, mf.open() as f: x = f.read(1, out_shape=(SH, SH), resampling=Resampling.average).astype(np.float32)
                good &= x > 0; B[b] = (x - (1000 if int(l1[1]) >= 400 else 0)) / 10000
        N = H * W; n = np.bincount(cell[good], minlength=N); tot = np.bincount(cell[cell >= 0], minlength=N); k = np.where((n >= 60) & (n >= .3 * tot))[0]
        if not len(k): return None
        M = np.stack([cellstats(B[b], cell, good, N)[k] if b in B else np.full(len(k), np.nan) for b in COLS] + [cellstats(B[b], cell, good, N, True)[1][k] if b in B else np.full(len(k), np.nan) for b in STD], 1)
        geo = np.array([it["sun"] or np.nan, it["saz"] or np.nan, l1[2] if l1 else np.nan], np.float32)
        return dict(day=np.full(len(k), int(it["day"]), np.int32), cell=k.astype(np.int32), frac=(n[k] / np.maximum(tot[k], 1)).astype(np.float32), X=np.column_stack([M, np.tile(geo, (len(k), 1))]).astype(np.float32))
    except Exception as e: return f"{it['tile']} {it['day']} {e!r}"[:300]

def scenes_worker(job):
    os.environ.update(ENV); its, idx, tf, H, W, stop = job
    def one(i): return "time limit" if time.time() > stop else scene(i, idx.get(i["tile"], {}).get(i["day"]), tf, H, W)
    with ThreadPoolExecutor(24) as ex: return list(ex.map(one, its))

def s5_day(job):
    """day -> gas columns on the 5 km grid (mean of valid pixels of all orbits)"""
    import rasterio; from rasterio.windows import from_bounds; from rasterio.warp import reproject, Resampling; from rasterio.transform import Affine
    day, tf, H, W = job; out = np.full((len(GAS), H * W), np.nan, np.float32); D = dt.date(int(day[:4]), int(day[4:6]), int(day[6:])); dst = Affine(tf[0], 0, tf[1], 0, tf[2], tf[3]); err = ""
    west, east, north, south = tf[1], tf[1] + W * tf[0], tf[3], tf[3] + H * tf[2]
    for i, (g, (p, var, q)) in enumerate(GAS.items()):
        try:
            keys = []
            for src in ("RPRO", "OFFL"):
                keys = re.findall(r"<Key>([^<]*\.tif)</Key>", get(f"{S5}?list-type=2&max-keys=1000&prefix=COGT/{src}/L2__{p}/{D:%Y/%m/%d}/").decode()); 
                if any(var + "_4326" in k for k in keys): break
            S, C, seen = np.zeros((H, W)), np.zeros((H, W)), set()
            for k in sorted((k for k in keys if k.endswith(var + "_4326.tif")), reverse=True):
                t = re.search(r"_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{5})_", k)
                if not t or t[2] in seen or not "T05" <= t[1][8:11] <= "T09": continue
                seen.add(t[2]); qk = re.sub(r"_PRODUCT_.*", "_PRODUCT_qa_value_4326.tif", k)
                if qk not in keys: err += f" no qa {g}"; continue
                A = []
                for kk in (k, qk):
                    with rasterio.open("/vsicurl/" + S5 + kk) as f:
                        w = from_bounds(west - .1, south - .1, east + .1, north + .1, f.transform).round_offsets().round_lengths(); x = f.read(1, window=w, boundless=True, fill_value=f.nodata if f.nodata is not None else np.nan).astype(np.float64); tr = f.window_transform(w)
                        A.append((np.where((x == f.nodata) | ~np.isfinite(x) | (np.abs(x) > 1e30), np.nan, x), tr))
                x, tr = A[0]; Q = np.full(x.shape, np.nan); reproject(A[1][0], Q, src_transform=A[1][1], dst_transform=tr, src_crs="EPSG:4326", dst_crs="EPSG:4326", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
                if np.nanmax(Q, initial=0) > 1.5: Q = Q / 100
                v = np.where(Q >= q, x, np.nan)
                if not np.isfinite(v).any(): continue
                z = np.full((H, W), np.nan); reproject(v, z, src_transform=tr, dst_transform=dst, src_crs="EPSG:4326", dst_crs="EPSG:4326", src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average if abs(tr.a) < tf[0] else Resampling.bilinear)
                m = np.isfinite(z); S[m] += z[m]; C[m] += 1
            out[i] = np.where(C > 0, S / np.maximum(C, 1), np.nan).reshape(-1)
        except Exception as e: err += f" {g} {e!r}"[:200]
    return day, out, err

def s5_worker(job):
    os.environ.update(ENV); days, tf, H, W = job
    with ThreadPoolExecutor(12) as ex: return list(ex.map(s5_day, [(d, tf, H, W) for d in days]))

def modis(span, tf, H, W):
    """8-day emissivity at 8.6, 11 and 12 um and day surface temperature per cell"""
    from rasterio.io import MemoryFile; from pyproj import Transformer
    os.environ.update(ENV); F, u, b = [], "https://planetarycomputer.microsoft.com/api/stac/v1/search", None
    for y in range(int(span[0][:4]), int(span[1][:4]) + 1):
        b = {"collections": ["modis-21A2-061"], "bbox": BBOX, "datetime": f"{max(span[0], f'{y}-01-01')}/{min(span[1], f'{y}-12-31')}", "limit": 500}
        while b:
            j = json.loads(get(u, b)); F += j["features"]; nx = [l for l in j.get("links", []) if l["rel"] == "next"]; b = nx[0].get("body") if nx else None
    tok = [None, 0]; V = ["Emis_29", "Emis_31", "Emis_32", "LST_Day_1KM"]; N = H * W
    def token():
        if time.time() - tok[1] > 1200: tok[:] = [json.loads(get("https://planetarycomputer.microsoft.com/api/sas/v1/token/modiseuwest/modis-061-cogs"))["token"], time.time()]
        return tok[0]
    token(); geo = {}
    def one(f):
        try:
            r = []; h = re.search(r"h\d\dv\d\d", f["id"])[0]
            for v in V:
                with MemoryFile(get(f["assets"][v]["href"] + "?" + token())) as mf, mf.open() as s:
                    x = s.read(1).astype(np.float32)
                    if h not in geo:
                        xx, yy = np.meshgrid(s.transform.c + (np.arange(s.width) + .5) * s.transform.a, s.transform.f + (np.arange(s.height) + .5) * s.transform.e); lo, la = Transformer.from_crs(s.crs, "EPSG:4326", always_xy=True).transform(xx, yy); geo[h] = cell_of(lo, la, tf, H, W)
                c = geo[h]; ok = (c >= 0) & (x > 0) & ((x < 255) if v[0] == "E" else True); n = np.bincount(c[ok], minlength=N); r.append((np.bincount(c[ok], x[ok] * (.002 if v[0] == "E" else .02) + (.49 if v[0] == "E" else 0), N), n))
            d = re.search(r"\.A(\d{7})\.", f["id"])[1]; return d, f["id"][:3], np.array([q[0] for q in r]), np.array([q[1] for q in r])
        except Exception as e: return repr(e)[:200]
    A = {}
    with ThreadPoolExecutor(24) as ex: R = list(ex.map(one, F))
    for r in R:
        if isinstance(r, str): continue
        a = A.setdefault(r[0], [np.zeros((4, N)), np.zeros((4, N))]); a[0] += r[2]; a[1] += r[3]
    bad = [r for r in R if isinstance(r, str)]; log("MODIS", len(F), "files,", len(bad), "failed", bad[:2]); D = sorted(A)
    return np.array([int((dt.datetime.strptime(d, "%Y%j")).strftime("%Y%m%d")) for d in D]), np.stack([np.where(A[d][1] >= 5, A[d][0] / np.maximum(A[d][1], 1), np.nan) for d in D]).astype(np.float32)

def main(out, span, cloud, hours):
    import glob; t0 = time.time(); ref = sorted(glob.glob("/kaggle/input/**/s5p_2*.tif", recursive=True))[0]; tf, H, W = grid(ref); log("grid", tf, H, W)
    its = catalogue(span, cloud); tiles = sorted({i["tile"] for i in its}); log(len(its), "scenes,", len(tiles), "tiles,", len({i['day'] for i in its}), "days")
    with ThreadPoolExecutor(16) as ex: idx = dict(zip(tiles, ex.map(l1c_index, tiles)))
    log("raw product found for", sum(i["day"] in idx[i["tile"]] for i in its), "scenes"); days = sorted({i["day"] for i in its})
    t, e = modis(span, tf, H, W); np.savez_compressed(f"{out}/modis_emis.npz", days=t, E=e, names=["E29", "E31", "E32", "LST"]); log("MODIS saved", e.shape, "mean", np.nanmean(e, (0, 2)).round(3))
    ch = [days[i::max(len(days) // 24, 1)] for i in range(max(len(days) // 24, 1))]; G = {}; er = []
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(s5_worker, [(c, tf, H, W) for c in ch])):
            for d, o, m in r: G[d] = o; er += [f"{d}{m}"] if m else []
            if k % 8 == 0: log(f"gas days {len(G)}/{len(days)}")
    Z = np.stack([G[d] for d in days]); np.savez_compressed(f"{out}/gas_days.npz", days=np.array(days, int), Z=Z, names=list(GAS))
    for i, g in enumerate(GAS): z = Z[:, i]; log(g, "valid", round(float(np.isfinite(z).mean()), 3), "median", float(np.nanmedian(z)), "negative share", round(float((z[np.isfinite(z)] < 0).mean()), 3))
    import rasterio; A, B = [], []                                                                        # alignment: new daily maps against the trusted 5-day maps, also shifted by a cell
    for fn in sorted(glob.glob(os.path.dirname(ref) + "/s5p_2*.tif"))[::12]:
        d0 = dt.datetime.strptime(re.search(r"s5p_(\d{8})", fn)[1], "%Y%m%d"); j = [k for k, d in enumerate(days) if 0 <= (dt.datetime.strptime(d, "%Y%m%d") - d0).days < 5]
        if j:
            with rasterio.open(fn) as f: A.append(f.read(1)[:H, :W].astype(float))
            B.append(np.nanmean(Z[j, 0], 0).reshape(H, W))
    if A:
        A, B = np.array(A), np.array(B); A[~(A > 0)] = np.nan
        for sh in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (3, 0), (0, 3)): C = np.roll(B, sh, (1, 2)); m = np.isfinite(A) & np.isfinite(C); log("NO2 agreement with trusted maps, shift", sh, "r", round(float(np.corrcoef(A[m], C[m])[0, 1]), 3), "ratio", round(float(np.median(C[m]) / np.median(A[m])), 3), "windows", len(A))
    log("gas errors", len(er), er[:4]); stop = t0 + hours * 3600; rg = np.random.default_rng(0); o = rg.permutation(len(its)); ch = [[its[j] for j in o[i:i + 48]] for i in range(0, len(o), 48)]; R, F = [], []   # random order: a time limit would not drop a year
    with ProcessPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(scenes_worker, [(c, {t: {i["day"]: idx[t][i["day"]] for i in c if i["tile"] == t and i["day"] in idx[t]} for t in {i["tile"] for i in c}}, tf, H, W, stop) for c in ch])):
            R += [q for q in r if isinstance(q, dict)]; F += [q for q in r if isinstance(q, str)]
            if k % 10 == 0: log(f"scenes {(k + 1) * 48}/{len(its)}, rows {sum(len(q['cell']) for q in R)}, failed {len(F)} {F[-1:]}")
    D = {k: np.concatenate([q[k] for q in R]) for k in R[0]}; names = COLS + ["sd_" + b for b in STD] + ["sun_el", "sun_az", "orbit"]; np.savez_compressed(f"{out}/s2_bands13.npz", names=names, shape=[H, W], tf=tf, **D)
    log("saved", D["X"].shape, "failed", len(F), F[:3]); [log(n, "median", round(float(np.nanmedian(D["X"][:, i])), 4), "missing", round(float(np.isnan(D["X"][:, i]).mean()), 3)) for i, n in enumerate(names)]

if __name__ == "__main__": main("/kaggle/working", ("2023-03-01", "2023-03-31") if SMOKE else ("2019-01-01", "2025-12-31"), 25, 9)
