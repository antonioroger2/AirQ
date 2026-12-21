#!/usr/bin/env python3
"""s2_no2_plume.py - can raw Sentinel-2 (L1C, top of atmosphere) see NO2 directly downwind of Neyveli?
Method after Varon et al. 2024 (PNAS, 10.1073/pnas.2317077121): NO2 absorbs in ultrablue B1 (and less in blue B2), so log(target / plume-free
reference scene) dips downwind. References: most similar red band within a year, wind direction >= 60 deg away. Changes from the paper:
  - the change explained by green, red and SWIR (NO2 is almost transparent there; soil, crops, haze are not) is regressed out;
  - many weak scenes are averaged in a wind-aligned frame instead of hand-picking plumes.
Positive control: Riyadh PP9 (paper). Negative controls: sites without a plant; wind directions swapped between scenes of similar season.
Wind (Open-Meteo archive, reanalysis) is used ONLY to check the signal, never as an input of the AirQ forecast."""
import json, os, re, sys, time, urllib.request, urllib.parse, numpy as np
from concurrent.futures import ThreadPoolExecutor
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
GCS = "https://storage.googleapis.com/"; BK = "gcp-public-data-sentinel-2"; BANDS = ["B01", "B02", "B03", "B04", "B11"]; NP = 334; PX = 60.0    # 20 km window at 60 m
SITES = {"Neyveli": ("44PLT", 11.5700, 79.4500, 1, 5), "Cuddalore ITPCL": ("44PLT", 11.5214, 79.7515, 1, 5), "no plant A": ("44PLT", 11.1500, 79.6500, 0, 5),
         "no plant B": ("44PLT", 11.1500, 79.4000, 0, 5), "no plant C": ("44PLT", 10.9500, 79.5000, 0, 5),
         "Riyadh PP9": ("", 24.9500, 47.0650, 1, 8), "Riyadh no plant": ("", 24.7800, 47.2500, 0, 8)}
SA = 45.0                                                    # m2/mol, B1 cross-section x air mass factor (paper: 0.002 mol/m2 -> ~9 % extinction)

def geometry():
    ax = (np.arange(NP) - (NP - 1) / 2) * PX / 1000; x, y = np.meshgrid(ax, -ax); return x, y, np.hypot(x, y)
X, Y, RR = geometry()

def sector(wdir_from, off=0, half=25, r0=1.0, r1=8.0):
    """pixels downwind (off=0), upwind (180) or crosswind (+-90) of the centre; wdir_from is the direction the wind comes FROM, degrees"""
    to = np.radians(wdir_from + 180 + off); c = (X * np.sin(to) + Y * np.cos(to)) / np.maximum(RR, 1e-6); return (RR > r0) & (RR < r1) & (c > np.cos(np.radians(half)))

def angdiff(a, b): return np.abs((a - b + 180) % 360 - 180)

def retrieve(L, day, wd, ws, ok, minref=1, nref=4):
    """L scenes x bands x H x W log reflectance -> per scene residual (target minus reference) maps for B1 and B2, green/red/SWIR changes removed"""
    n = len(L); red = L[:, 3].reshape(n, -1)[:, ::7]; out = {}
    for i in range(n):
        if ws[i] < 2: continue
        c = np.where((np.abs(day - day[i]) <= 365) & (angdiff(wd, wd[i]) >= 60) & (ws >= 2) & (np.arange(n) != i))[0]
        if len(c) < minref: continue
        d = red[c] - red[i]; rm = np.nanstd(d, 1); c = c[np.argsort(rm)[:nref]]
        with np.errstate(all="ignore"): D = L[i] - np.nanmean(L[c], 0)
        g = ok[i] & ok[c].all(0) & np.isfinite(D).all(0)
        g &= (np.abs(D - np.nanmedian(np.where(g, D, np.nan), (1, 2))[:, None, None]) < .2).all(0)
        if g.mean() < .6: continue
        fit = g & ~sector(wd[i], half=40, r0=.3, r1=12); A = np.column_stack([np.ones(fit.sum()), D[2][fit], D[3][fit], D[4][fit], X[fit], Y[fit]])
        B = np.column_stack([np.ones(NP * NP), D[2].ravel(), D[3].ravel(), D[4].ravel(), X.ravel(), Y.ravel()]); r = []
        for b in (0, 1):
            w, *_ = np.linalg.lstsq(A, D[b][fit], rcond=None); r.append(np.where(g, D[b] - (B @ w).reshape(NP, NP), np.nan))
        out[i] = np.array(r, np.float32)
    return out

def contrast(r, wdir):
    """optical-depth excess downwind: minus mean residual downwind + mean residual in the two crosswind sectors"""
    d, s = sector(wdir), sector(wdir, 90) | sector(wdir, -90)
    if np.isfinite(r[d]).mean() < .4 or np.isfinite(r[s]).mean() < .4: return np.nan
    return float(np.nanmean(r[s]) - np.nanmean(r[d]))

def expected_per_tonne(ws):
    """mean optical depth in the downwind sector (B1) for 1000 kg NOx/h: Gaussian plume, NOx/NO2 = 1.32, sigma_y = 0.12 x"""
    x = X * 0 + Y; y = X; m = 1000 / 3600 / .046 / 1.32; sy = np.maximum(.12 * x, .05) * 1000; col = np.where(x > 0, m / (max(ws, 2) * np.sqrt(2 * np.pi) * sy) * np.exp(-.5 * (y * 1000 / sy) ** 2), 0)
    s = sector(180.0); return SA * float(col[s].mean() - col[sector(180.0, 90)].mean())

def summary(res, wd, ws, day, seed=0):
    g = np.random.default_rng(seed); k = sorted(res); mon = np.array([(day[i] % 365.25) for i in k]); T = {}
    for b, nm in ((0, "B1"), (1, "B2")):
        v = np.array([contrast(res[i][b], wd[i]) for i in k]); ok = np.isfinite(v); v_ = v[ok]
        if len(v_) < 5: continue
        bs = [np.mean(g.choice(v_, len(v_))) for _ in range(2000)]; null = []
        near = [[j for j in range(len(k)) if min(abs(mon[i] - mon[j]), 365.25 - abs(mon[i] - mon[j])) < 60 and angdiff(wd[k[i]], wd[k[j]]) > 30] for i in range(len(k))]
        for _ in range(100):
            q = [contrast(res[k[i]][b], wd[k[g.choice(near[i])]]) if near[i] else np.nan for i in range(len(k))]; null.append(np.nanmean(q))
        T[nm] = dict(scenes=len(v_), tau_pct=100 * v_.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5), share_positive=float((v_ > 0).mean()),
                     p_shuffled_wind=(1 + sum(q >= v_.mean() for q in null)) / (1 + len(null)), shuffled_mean_pct=100 * np.mean(null), per_scene_sd_pct=100 * v_.std())
    e = np.mean([expected_per_tonne(ws[i]) for i in k]) if k else np.nan
    if "B1" in T:
        se = T["B1"]["per_scene_sd_pct"] / 100; T["B1"].update(kg_h_implied=1000 * T["B1"]["tau_pct"] / 100 / e, limit_one_scene_kg_h=2000 * se / e, limit_stack_kg_h=2000 * se / np.sqrt(T["B1"]["scenes"]) / e)
    return T

def getj(u, data=None):
    for k in range(5):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, data=json.dumps(data).encode() if data else None, headers={"Content-Type": "application/json"} if data else {}), timeout=60))
        except Exception as e: time.sleep(2 * k + 1); err = e
    raise err

def scenes(tile, lat, lon, cloud, span):
    q = {"collections": ["sentinel-2-l1c"], "query": {"eo:cloud_cover": {"lt": cloud}}, "limit": 500, "datetime": span}
    q.update({"intersects": {"type": "Point", "coordinates": [lon, lat]}}); f = getj("https://earth-search.aws.element84.com/v1/search", q)["features"]
    from collections import Counter
    tile = tile or Counter(x["properties"]["grid:code"][5:] for x in f).most_common(1)[0][0]; days = {x["properties"]["datetime"][:10].replace("-", "") for x in f if x["properties"]["grid:code"][5:] == tile}
    pre = f"tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/"; tok, S = "", {}
    while True:
        j = getj(f"{GCS}storage/v1/b/{BK}/o?prefix={pre}&delimiter=/&maxResults=1000" + (f"&pageToken={urllib.parse.quote(tok)}" if tok else ""))
        for p in j.get("prefixes", []):
            m = re.search(r"MSIL1C_(\d{8})T\d+_N(\d{4})", p)
            if m and m[1] in days and (m[1] not in S or m[2] > S[m[1]][1]): S[m[1]] = (p, m[2])
        tok = j.get("nextPageToken", "")
        if not tok: break
    log(f"{tile}: {len(days)} clear days in the catalogue, {len(S)} found in the public bucket"); return tile, S

def bandfiles(p):
    j = getj(f"{GCS}storage/v1/b/{BK}/o?prefix={urllib.parse.quote(p + 'GRANULE/')}&maxResults=400&fields=items(name)"); return {n["name"][-7:-4]: n["name"] for n in j["items"] if n["name"].endswith(".jp2") and "IMG_DATA" in n["name"]}

def main(out):
    import rasterio, pandas as pd
    from rasterio.warp import transform; from rasterio.windows import from_bounds; from rasterio.enums import Resampling
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE", GDAL_NUM_THREADS="1")
    rows, stacks, series = [], {}, []; cat = {}
    def one(job):
        s, dt, nm, base, lat, lon = job
        try:
            r = []
            for b in BANDS:
                with rasterio.open("/vsicurl/" + GCS + BK + "/" + nm[b]) as f:
                    (x,), (y,) = transform("EPSG:4326", f.crs, [lon], [lat]); h = NP * PX / 2
                    r.append(f.read(1, window=from_bounds(x - h, y - h, x + h, y + h, f.transform), out_shape=(NP, NP), resampling=Resampling.average, boundless=True, fill_value=0).astype(np.float32))
            r = np.array(r); bad = (r <= 0).any(0); r = (r - (1000 if int(base) >= 400 else 0)) / 10000; bad |= (r <= .002).any(0) | ((r[2] - r[4]) / (r[2] + r[4] + 1e-6) > .1)      # no data, water
            return s, dt, np.where(bad, np.nan, np.log(np.maximum(r, 1e-4))).astype(np.float32), ~bad
        except Exception as e: return s, dt, None, repr(e)
    jobs = []
    for s, (tile, lat, lon, _, hr) in SITES.items():
        grp = "R" if s.startswith("Riyadh") else "N"
        if grp not in cat:
            _, S = scenes(tile, lat, lon, 5 if grp == "R" else 12, "2019-01-01T00:00:00Z/2021-12-31T23:59:59Z" if grp == "R" else "2017-01-01T00:00:00Z/2026-12-31T23:59:59Z")
            with ThreadPoolExecutor(16) as ex: fl = dict(zip(S, ex.map(lambda q: bandfiles(q[0]), S.values())))
            cat[grp] = {d: (fl[d], S[d][1]) for d in S if all(b in fl[d] for b in BANDS)}
        jobs += [(s, d, *cat[grp][d], lat, lon) for d in cat[grp]]
    log(f"{len(jobs)} site-scenes to read"); got = {s: {} for s in SITES}; errs = []
    with ThreadPoolExecutor(24) as ex:
        for k, (s, d, L, ok) in enumerate(ex.map(one, jobs)):
            if L is None: errs.append(ok)
            elif ok.mean() > .5: got[s][d] = (L, ok)
            if k % 200 == 0: log("read", k)
    log(f"read failures {len(errs)}", errs[:2])
    for s, (tile, lat, lon, plant, hr) in SITES.items():
        D = sorted(got[s]); 
        if len(D) < 8: log(s, "too few scenes", len(D)); continue
        w = getj(f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={D[0][:4]}-01-01&end_date={D[-1][:4]}-{'12-31' if D[-1][:4] < '2026' else '12-10'}&hourly=wind_speed_100m,wind_direction_100m&wind_speed_unit=ms&timezone=GMT")["hourly"]
        ix = {t: i for i, t in enumerate(w["time"])}; D = [d for d in D if f"{d[:4]}-{d[4:6]}-{d[6:]}T{hr:02d}:00" in ix and w["wind_speed_100m"][ix[f"{d[:4]}-{d[4:6]}-{d[6:]}T{hr:02d}:00"]] is not None]
        at = [ix[f"{d[:4]}-{d[4:6]}-{d[6:]}T{hr:02d}:00"] for d in D]; ws = np.array([w["wind_speed_100m"][i] for i in at], float); wd = np.array([w["wind_direction_100m"][i] for i in at], float)
        day = np.array([(pd.Timestamp(d) - pd.Timestamp("2017-01-01")).days for d in D]); L = np.stack([got[s][d][0] for d in D]); ok = np.stack([got[s][d][1] for d in D])
        cl = np.nanmedian(L[:, 0], (1, 2)); keep = cl < np.median(cl) + .25; L, ok, D, ws, wd, day = L[keep], ok[keep], [d for d, k in zip(D, keep) if k], ws[keep], wd[keep], day[keep]     # hazy / cloudy windows
        res = retrieve(L, day, wd, ws, ok); T = summary(res, wd, ws, day); log(s, f"{len(D)} scenes, {len(res)} retrieved")
        for b, t in T.items(): rows.append(dict(site=s, plant=plant, band=b, **t)); print("   ", rows[-1], flush=True)
        for i in res: series.append(dict(site=s, date=D[i], wind_from=wd[i], wind_ms=ws[i], tau_B1=contrast(res[i][0], wd[i]), tau_B2=contrast(res[i][1], wd[i])))
        from scipy.ndimage import rotate
        rot = [rotate(np.where(np.isfinite(res[i][0]), -res[i][0], 0), -(180 - wd[i]) , reshape=False, order=1) for i in res]; stacks[s] = 100 * np.mean(rot, 0) if rot else np.zeros((NP, NP))
    pd.DataFrame(rows).to_csv(f"{out}/plume_summary.csv", index=False); S = pd.DataFrame(series); S.to_csv(f"{out}/plume_scenes.csv", index=False)
    try:                                                     # does the dip grow with TROPOMI NO2 around Neyveli in the same 5-day window?
        import glob
        F = sorted(glob.glob("/kaggle/input/**/s5p_2*.tif", recursive=True)); dt = pd.to_datetime([os.path.basename(f)[4:12] for f in F]); q = S[(S.site == "Neyveli") & S.tau_B1.notna()].copy(); v = []
        for d in pd.to_datetime(q.date):
            i = dt.searchsorted(d, side="right") - 1; v.append(np.nan)
            if i >= 0 and (d - dt[i]).days < 5:
                with rasterio.open(F[i]) as f: a = f.read(1); r, c = f.index(79.45, 11.57); near = np.nanmean(a[r - 1:r + 2, c - 1:c + 2]); v[-1] = near - np.nanmedian(a[max(r - 10, 0):r + 11, max(c - 10, 0):c + 11])
        q["s5p"] = v; q = q.dropna(subset=["s5p"]); print("Neyveli S2 dip vs S5P NO2 excess: n", len(q), "Spearman", round(q.tau_B1.corr(q.s5p, method="spearman"), 3))
    except Exception as e: print("S5P check failed", repr(e))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(1, len(stacks), figsize=(4 * len(stacks), 4.4))
    from scipy.ndimage import gaussian_filter
    for a_, (s, m) in zip(np.atleast_1d(ax), stacks.items()):
        m = gaussian_filter(m, 4); q = max(np.percentile(np.abs(m), 99), 1e-6); im = a_.imshow(m, cmap="RdBu_r", vmin=-q, vmax=q, extent=(-10, 10, -10, 10)); a_.plot(0, 0, "k^"); a_.set_title(f"{s}\ndownwind = up; km"); plt.colorbar(im, ax=a_, shrink=.7, label="B1 dip (%)")
    plt.tight_layout(); plt.savefig(f"{out}/plume_stacks.png", dpi=110); log("done")

if __name__ == "__main__": main("/kaggle/working")
