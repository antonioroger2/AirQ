#!/usr/bin/env python3
"""s2_no2_plume2.py - NO2 and haze separated in raw Sentinel-2 plumes, 19 plants + 19 matched places without a plant.
Version 1 found NO2 at Riyadh but a brightening at Neyveli that hides any NO2. Here both are fitted together from B1, B2, B3, B4:
    change downwind_b = - tau * NO2_b  +  beta * (wavelength_b / 560)^(-alpha) / R_b
NO2 absorbs (a FRACTION of the light, strongest in B1); haze ADDS light (relatively more over dark ground), smoothly with wavelength.
Surface change is removed with NIR and SWIR only (no NO2 there). Filters no longer reject scenes because crops changed.
PRIMARY TEST (fixed before running): tau at Indian coal plants minus tau at their matched no-plant sites, paired over sites.
Known plumes added to the real images (injection) show how much NO2 the method can recover. Wind is used for verification only."""
import os, re, sys, time, json, urllib.request, urllib.parse, numpy as np
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
GCS = "https://storage.googleapis.com/"; BK = "gcp-public-data-sentinel-2"; BANDS = ["B01", "B02", "B03", "B04", "B8A", "B11", "B12"]; NP = 334; PX = 60.0
LAM = np.array([443., 492., 560., 665.]); NO2 = np.array([1., .55, .18, .02]); SA = 45.0; SPAN = ("2018-01-01", "2025-12-31"); MAXS = 130
P = {"Riyadh PP9": ("SAU", 24.950, 47.065, 7), "Riyadh PP8": ("SAU", 24.597, 46.572, 7), "Matimba": ("ZAF", -23.6678, 27.6128, 8), "Kendal": ("ZAF", -26.0880, 28.9689, 8), "Majuba": ("ZAF", -27.0955, 29.7706, 8),
     "Neyveli": ("IND", 11.570, 79.450, 5), "Mettur": ("IND", 11.7696, 77.8138, 5), "Thoothukudi": ("IND", 8.7635, 78.1753, 5), "Vallur": ("IND", 13.2371, 80.3023, 5), "Bellary": ("IND", 15.1932, 76.7195, 5),
     "Rayalaseema": ("IND", 14.7040, 78.4577, 5), "Kudgi": ("IND", 16.4994, 75.8349, 5), "Raichur": ("IND", 16.3532, 77.3422, 5), "Ramagundam": ("IND", 18.7572, 79.4560, 5), "Chandrapur": ("IND", 20.0063, 79.2900, 5),
     "Tirora": ("IND", 21.4129, 79.9671, 5), "Singaji": ("IND", 22.0971, 76.5317, 5), "Vindhyachal": ("IND", 24.0983, 82.6719, 5), "Suratgarh": ("IND", 29.1790, 74.0202, 5)}
_ax = (np.arange(NP) - (NP - 1) / 2) * PX / 1000; X, Y = np.meshgrid(_ax, -_ax); RR = np.hypot(X, Y); G = np.column_stack([np.ones(NP * NP), X.ravel(), Y.ravel()])
angdiff = lambda a, b: np.abs((a - b + 180) % 360 - 180)

def sector(w, off=0, half=25, r0=1., r1=8.):
    t = np.radians(w + 180 + off); return (RR > r0) & (RR < r1) & ((X * np.sin(t) + Y * np.cos(t)) / np.maximum(RR, 1e-6) > np.cos(np.radians(half)))

def plume(w, ws, Q=1000.):
    """B1 optical depth of a Gaussian NO2 plume from Q kg NOx/h"""
    t = np.radians(w + 180); al = X * np.sin(t) + Y * np.cos(t); cr = (X * np.cos(t) - Y * np.sin(t)) * 1000; sy = np.maximum(.12 * al, .06) * 1000
    return SA * np.where(al > 0, Q / 3600 / .046 / 1.32 / (max(ws, 2) * np.sqrt(2 * np.pi) * sy) * np.exp(-.5 * (cr / sy) ** 2), 0)

def contrasts(L, day, wd, ws, nref=6, shuffles=0, seed=0, stack=False):
    """L: scenes x 7 x H x W log reflectance (nan = unusable). Returns per-scene downwind-minus-crosswind change in B1..B4, and the same for wrong winds"""
    n = len(L); red = L[:, 3].reshape(n, -1)[:, ::7]; g = np.random.default_rng(seed); C, S, ids = [], [], []; ST, CN = np.zeros((NP, NP)), np.zeros((NP, NP))
    for i in range(n):
        if ws[i] < 2: continue
        c = np.where((np.abs(day - day[i]) <= 400) & (angdiff(wd, wd[i]) >= 60) & (ws >= 2) & (np.arange(n) != i))[0]
        if not len(c): continue
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            c = c[np.argsort(np.nanstd(red[c] - red[i], 1))[:nref]]; D = L[i] - np.nanmean(L[c], 0); D = D - np.nanmedian(D, (1, 2))[:, None, None]
        ok = np.isfinite(D).all(0) & (np.abs(D[:4]) < .2).all(0) & (np.abs(D[4:]) < .6).all(0)
        if ok.mean() < .3: continue
        A = np.column_stack([G, D[4].ravel(), D[5].ravel(), D[6].ravel()]); f = (ok & ~sector(wd[i], half=40, r0=.3, r1=14)).ravel(); f &= (np.arange(len(f)) % 5 == 0)
        if f.sum() < 2000: continue
        W, *_ = np.linalg.lstsq(A[f], D[:4].reshape(4, -1).T[f], rcond=None); R = np.where(ok, (D[:4].reshape(4, -1).T - np.nan_to_num(A) @ W).T.reshape(4, NP, NP), np.nan)
        def con(w):
            d, s = sector(w) & ok, (sector(w, 90) | sector(w, -90)) & ok
            return R[:, d].mean(1) - R[:, s].mean(1) if d.sum() > 1200 and s.sum() > 2400 else np.full(4, np.nan)
        v = con(wd[i])
        if not np.isfinite(v).all(): continue
        C.append(v); ids.append(i)
        near = np.where((np.minimum(np.abs(day - day[i]) % 365.25, 365.25 - np.abs(day - day[i]) % 365.25) < 60) & (angdiff(wd, wd[i]) > 30))[0]
        S.append([con(wd[g.choice(near)]) if len(near) else np.full(4, np.nan) for _ in range(shuffles)])
        if stack:
            from scipy.ndimage import rotate
            z = -(R[0] - R[1]); m = np.isfinite(z); q = wd[i] - 180; ST += rotate(np.where(m, z, 0), q, reshape=False, order=1); CN += rotate(m.astype(float), q, reshape=False, order=1)
    return np.array(C), np.array(S), ids, 100 * ST / np.maximum(CN, 1)

def unmix(y, cov, R0, no2=NO2):
    """GLS fit of tau (NO2) and beta (haze) with the haze colour alpha scanned; returns tau, beta, alpha, chi2 (1 d.o.f.)"""
    Ci = np.linalg.pinv(cov); best = None
    for al in np.arange(0, 2.51, .25):
        M = np.column_stack([-no2, (LAM / 560) ** -al / R0]); K = M.T @ Ci; p = np.linalg.solve(K @ M, K @ y); r = y - M @ p; q = r @ Ci @ r
        if best is None or q < best[3]: best = (p[0], p[1], al, q)
    return best

def trim(C):
    """mean over scenes after dropping the 10 % with the largest overall change"""
    m = np.median(C, 0); d = np.abs(C - m).sum(1); return C[d <= np.quantile(d, .9)]

def estimate(C, S, R0, seed=0, nb=400):
    g = np.random.default_rng(seed); T = trim(C); n = len(T); cov = (np.cov(T.T) + np.eye(4) * 1e-8) / n; y = T.mean(0); t, b, al, q = unmix(y, cov, R0)
    bs = np.array([unmix(T[g.integers(0, n, n)].mean(0), cov, R0)[:2] for _ in range(nb)]); alt = [unmix(y, cov, R0, np.array(v))[0] for v in ([1, .47, .1, .02], [1, .65, .25, .03])]
    r = dict(scenes=len(C), tau=100 * t, lo=100 * np.percentile(bs[:, 0], 2.5), hi=100 * np.percentile(bs[:, 0], 97.5), se=100 * bs[:, 0].std(), haze=1000 * b, haze_lo=1000 * np.percentile(bs[:, 1], 2.5), haze_hi=1000 * np.percentile(bs[:, 1], 97.5),
             alpha=al, chi2=q, tau_sig_low=100 * min(alt), tau_sig_high=100 * max(alt), **{f"d{b_}": 100 * v for b_, v in zip(("B1", "B2", "B3", "B4"), y)})
    if S.size:
        nu = []
        for k in range(S.shape[1]):
            z = S[:, k]; z = z[np.isfinite(z).all(1)]
            if len(z) > 8: z = trim(z); nu.append(100 * unmix(z.mean(0), (np.cov(z.T) + np.eye(4) * 1e-8) / len(z), R0)[0])
        if nu: r.update(p_wind=(1 + sum(v >= 100 * t for v in nu)) / (1 + len(nu)), wrong_wind_tau=float(np.mean(nu)))
    return r

def getj(u, data=None, tries=7):
    for k in range(tries):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, data=json.dumps(data).encode() if data else None, headers={"Content-Type": "application/json"} if data else {}), timeout=90))
        except Exception as e: err = e; time.sleep(3 * 2 ** min(k, 4))
    raise err

def scenes(lat, lon):
    f = getj("https://earth-search.aws.element84.com/v1/search", {"collections": ["sentinel-2-l1c"], "query": {"eo:cloud_cover": {"lt": 10}}, "limit": 1000, "datetime": f"{SPAN[0]}T00:00:00Z/{SPAN[1]}T23:59:59Z", "intersects": {"type": "Point", "coordinates": [lon, lat]}})["features"]
    from collections import defaultdict
    T = defaultdict(set); [T[x["properties"]["grid:code"][5:]].add(x["properties"]["datetime"][:10].replace("-", "")) for x in f]
    # the tile whose centre is nearest keeps the whole 20 km window inside the image
    ce = {x["properties"]["grid:code"][5:]: x["properties"]["proj:centroid"] for x in f if "proj:centroid" in x["properties"] and x["properties"].get("s2:degraded_msi_data_percentage", 0) < 1}
    tile = max(T, key=lambda t: (len(T[t]) > 40, -np.hypot(ce.get(t, {"lat": 99})["lat"] - lat, ce.get(t, {"lon": 999}).get("lon", 999) - lon))); days = T[tile]; tok, S = "", {}
    while True:
        j = getj(f"{GCS}storage/v1/b/{BK}/o?prefix=tiles/{int(tile[:-3])}/{tile[-3]}/{tile[-2:]}/&delimiter=/&maxResults=1000" + (f"&pageToken={urllib.parse.quote(tok)}" if tok else ""))
        for p in j.get("prefixes", []):
            m = re.search(r"MSIL1C_(\d{8})T\d+_N(\d{4})", p)
            if m and m[1] in days and (m[1] not in S or m[2] > S[m[1]][1]): S[m[1]] = (p, m[2])
        tok = j.get("nextPageToken", "")
        if not tok: break
    k = sorted(S); k = [k[i] for i in np.unique(np.linspace(0, len(k) - 1, min(MAXS, len(k))).astype(int))] if k else []; return tile, {d: S[d] for d in k}

def site(job):
    import rasterio
    from rasterio.warp import transform; from rasterio.windows import from_bounds; from rasterio.enums import Resampling
    name, country, plant, lat, lon, wind, hr = job; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", GDAL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    try:
        tile, S = scenes(lat, lon)
        def one(d):
            try:
                j = getj(f"{GCS}storage/v1/b/{BK}/o?prefix={urllib.parse.quote(S[d][0] + 'GRANULE/')}&maxResults=400&fields=items(name)"); nm = {n["name"][-7:-4]: n["name"] for n in j["items"] if n["name"].endswith(".jp2") and "IMG_DATA" in n["name"]}; r = []
                for b in BANDS:
                    with rasterio.open("/vsicurl/" + GCS + BK + "/" + nm[b]) as f:
                        (x,), (y,) = transform("EPSG:4326", f.crs, [lon], [lat]); h = NP * PX / 2
                        r.append(f.read(1, window=from_bounds(x - h, y - h, x + h, y + h, f.transform), out_shape=(NP, NP), resampling=Resampling.average, boundless=True, fill_value=0).astype(np.float32))
                r = np.array(r); bad = (r <= 0).any(0); r = (r - (1000 if int(S[d][1]) >= 400 else 0)) / 10000; return d, np.where(bad | (r <= .002).any(0), np.nan, r).astype(np.float32)
            except Exception as e: return d, repr(e)
        with ThreadPoolExecutor(10) as ex: got = dict(ex.map(one, S))
        D = sorted(d for d, r in got.items() if not isinstance(r, str) and np.isfinite(r[0]).mean() > .5 and d in wind and wind[d][0] is not None); fail = [r for r in got.values() if isinstance(r, str)]
        if len(D) < 15: return dict(site=name, country=country, plant=plant, error=f"{len(D)} usable of {len(S)}; {fail[:1]}"), None, []
        R = np.stack([got[d] for d in D]); del got
        water = np.nanmedian((R[:, 2] - R[:, 5]) / (R[:, 2] + R[:, 5]), 0) > .15; R[:, :, water] = np.nan                     # permanent water only
        b1 = np.nanmedian(R[:, 0], (1, 2)); k = b1 < np.median(b1) * 1.3; R = R[k]; D = [d for d, q in zip(D, k) if q]
        import datetime; day = np.array([(datetime.datetime.strptime(d, "%Y%m%d") - datetime.datetime(2018, 1, 1)).days for d in D]); ws, wd = np.array([wind[d] for d in D], float).T
        R0 = np.nanmedian(R[:, :4], (0, 2, 3)); L = np.log(np.maximum(R, 1e-3)); L[~np.isfinite(R)] = np.nan; del R
        C, W, ids, st = contrasts(L, day, wd, ws, shuffles=60, stack=True)
        if len(C) < 10: return dict(site=name, country=country, plant=plant, error=f"only {len(C)} retrieved of {len(D)}"), None, []
        r = dict(site=name, country=country, plant=plant, tile=tile, usable=len(D), read_failures=len(fail), **estimate(C, W, R0))
        for i in range(len(L)): L[i, :4] -= plume(wd[i], ws[i], 3000.)[None] * NO2[:, None, None]                                                    # injection: 3000 kg/h in every scene, own wind
        Ci, _, ids2, _ = contrasts(L, day, wd, ws); e = estimate(Ci, np.zeros(0), R0, nb=2); truth = 100 * np.mean([(lambda p: p[sector(wd[i])].mean() - p[sector(wd[i], 90) | sector(wd[i], -90)].mean())(plume(wd[i], ws[i], 3000.)) for i in ids])
        r.update(R_B1=R0[0], injected_true=truth, injected_found=e["tau"] - r["tau"], kg_h=3000 * r["tau"] / max(e["tau"] - r["tau"], 1e-6), limit_kg_h=3000 * 2 * r["se"] / max(e["tau"] - r["tau"], 1e-6))
        return r, st, [dict(site=name, date=D[i], wind_from=wd[i], wind_ms=ws[i], **{f"d{b}": v for b, v in zip(BANDS[:4], c)}) for i, c in zip(ids, C)]
    except Exception as e:
        import traceback; return dict(site=name, country=country, plant=plant, error=traceback.format_exc()[-600:]), None, []

def main(out):
    import pandas as pd
    g = pd.read_csv("https://raw.githubusercontent.com/wri/global-power-plant-database/master/output_database/global_power_plant_database.csv", low_memory=False); g = g[g.primary_fuel.isin(["Coal", "Gas", "Oil"]) & (g.capacity_mw >= 100)]
    jobs = []
    for s, (c, lat, lon, hr) in P.items():
        w = getj(f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={SPAN[0]}&end_date={SPAN[1]}&hourly=wind_speed_100m,wind_direction_100m&wind_speed_unit=ms&timezone=GMT", tries=9)["hourly"]
        wind = {t[:10].replace("-", ""): (a, b) for t, a, b in zip(w["time"], w["wind_speed_100m"], w["wind_direction_100m"]) if t.endswith(f"T{hr:02d}:00")}
        cand = []
        for az in range(0, 360, 30):                          # matched control: 32 km away, on land side is checked later by the usable-pixel test, farthest from every plant
            a, o = lat + 32 * np.cos(np.radians(az)) / 111, lon + 32 * np.sin(np.radians(az)) / (111 * np.cos(np.radians(lat))); cand.append((np.min(np.hypot((g.latitude - a) * 111, (g.longitude - o) * 111 * np.cos(np.radians(lat)))), a, o))
        if s in ("Thoothukudi", "Vallur"): cand = [q for q in cand if q[2] < lon - .1]                                                                # keep coastal controls inland
        _, a, o = max(cand); jobs += [(s, c, 1, lat, lon, wind, hr), (s + " control", c, 0, a, o, wind, hr)]
    log(len(jobs), "sites"); rows, st, sc = [], {}, []
    with ProcessPoolExecutor(4) as ex:
        for r, m, q in ex.map(site, jobs):
            rows.append(r); sc += q; log({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
            if m is not None: st[r["site"]] = m
            pd.DataFrame(rows).to_csv(f"{out}/plume2_summary.csv", index=False)
    pd.DataFrame(sc).to_csv(f"{out}/plume2_scenes.csv", index=False); T = pd.DataFrame(rows).set_index("site"); rg = np.random.default_rng(0)
    for lab, sel in (("PRIMARY Indian coal", [s for s in P if P[s][0] == "IND"]), ("South African coal", [s for s in P if P[s][0] == "ZAF"]), ("Riyadh", [s for s in P if P[s][0] == "SAU"])):
        for col in ("tau", "haze"):
            d = np.array([T[col].get(s, np.nan) - T[col].get(s + " control", np.nan) for s in sel], float); d = d[np.isfinite(d)]
            if len(d) > 1:
                b = [rg.choice(d, len(d)).mean() for _ in range(5000)]; sg = np.array([np.mean(d * rg.choice([-1, 1], len(d))) for _ in range(5000)]); print(f"{lab} | {col}: plant - control {d.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}], sites {len(d)}, positive {(d > 0).sum()}, sign-flip p {np.mean(sg >= d.mean()):.4f}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from scipy.ndimage import gaussian_filter
    N = [s for s in P if s in st]; f, ax = plt.subplots(4, 10, figsize=(30, 13)); ax = ax.reshape(-1)
    for a in ax: a.axis("off")
    for k, s in enumerate(N):
        for z, q in ((s, k % 10 + 20 * (k // 10)), (s + " control", k % 10 + 20 * (k // 10) + 10)):
            if z in st: m = gaussian_filter(st[z], 5); v = max(np.percentile(np.abs(m), 99), 1e-6); ax[q].imshow(m, cmap="RdBu_r", vmin=-v, vmax=v, extent=(-10, 10, -10, 10)); ax[q].plot(0, 0, "k^"); ax[q].set_title(f"{z} (max {v:.2f} %)", fontsize=9)
    plt.suptitle("B1 dip minus B2 dip, downwind = up, 20 km windows"); plt.tight_layout(); plt.savefig(f"{out}/plume2_stacks.png", dpi=80); log("done")

if __name__ == "__main__": main("/kaggle/working")
