"""Corrected SO2 labels. The satellite's clean-air level is not zero: it depends on day, latitude and product version (before /
from Nov 2024). It is measured each day on other places near the same latitude and subtracted. Days with the noon sun below 30
degrees are left out: SO2 absorbs in the ultraviolet and the old product is far too high there.
Uses only Sentinel-5P itself: no plant list, no weather. LABELS ONLY."""

import glob, warnings, numpy as np

LEADS = [0, 5, 15, 30, 60, 120]


def dist(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return 6371 * np.arccos(np.clip(v @ v.T, -1, 1))


def weights(lat, lon, width=4.0, near=500):
    """how much place j counts for the background of place i: close in latitude, not a neighbour (its smoke must not be subtracted), crowded regions count once"""
    D = dist(lat, lon)
    w = np.exp(-0.5 * ((lat[:, None] - lat[None]) / width) ** 2) / (D < near).sum(1)[None]
    w[D < near] = 0
    return w


def background(P, W, least=8):
    """P days x places: each place's median that day. Returns the weighted median of the other places, days x places (nan = too few)"""
    o = np.full((len(P), len(W)), np.nan, np.float32)
    for t in range(len(P)):
        j = np.flatnonzero(np.isfinite(P[t]))
        if len(j) < least:
            continue
        j = j[np.argsort(P[t, j])]
        w = W[:, j]
        c = np.cumsum(w, 1)
        s = c[:, -1]
        k = np.minimum((c < s[:, None] / 2).sum(1), len(j) - 1)
        n = s**2 / np.maximum((w**2).sum(1), 1e-30)
        o[t] = np.where(n >= least, P[t, j[k]], np.nan)
    return o


def noon_sun(lat, days):
    """height of the noon sun in degrees, days x places; the satellite passes shortly after noon"""
    y = (days - days.astype("datetime64[Y]")).astype(int) + 1
    de = np.radians(-23.44 * np.cos(2 * np.pi * (y + 10) / 365.25))[:, None]
    la = np.radians(np.asarray(lat))[None]
    return np.degrees(np.arcsin(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de)))


def fill(B, days=5):
    """days with too few places: mean of the days around"""
    f = np.isfinite(B)
    a, n = np.zeros(B.shape), np.zeros(B.shape)
    for s in range(-days, days + 1):
        q = slice(max(s, 0), len(B) + min(s, 0))
        r = slice(max(-s, 0), len(B) + min(-s, 0))
        a[r] += np.where(f[q], B[q], 0)
        n[r] += f[q]
    return np.where(f, B, np.where(n > 0, a / np.maximum(n, 1), np.nan)).astype(np.float32)


def month(X, t, half=15, least=5):
    """X days x cells, t image days -> images x 6 x cells: mean of the days lead-15 .. lead+15, never before the image day itself, at least 5 days with a value"""
    h = np.isfinite(X)
    z = np.zeros((1, X.shape[1]))
    S = np.concatenate([z, np.cumsum(np.where(h, X, 0), 0, dtype=float)])
    N = np.concatenate([z.astype(int), np.cumsum(h, 0)])
    o = np.full((len(t), 6, X.shape[1]), np.nan, np.float32)
    for k, l in enumerate(LEADS):
        a, b = np.clip(t + max(l - half, 0), 0, len(X)), np.clip(t + l + half + 1, 0, len(X))
        n = N[b] - N[a]
        o[:, k] = np.where(n >= least, (S[b] - S[a]) / np.maximum(n, 1), np.nan)
    return o


def so2_labels(out="/kaggle/working"):
    """so2_background.npz: clean-air level, days x places. so2_month.npy: 31-day means for the six leads of every image"""
    warnings.simplefilter("ignore")
    find = lambda q: sorted(glob.glob(f"/kaggle/input/**/{q}", recursive=True))[0]
    m, D = np.load(find("meta.npz")), np.load(find("daily.npy"), mmap_mode="r")
    X = np.concatenate([np.asarray(D[a : a + 400, :, 1], np.float32) for a in range(0, len(D), 400)])
    X = X.reshape(len(D), -1, 400)
    first = np.datetime64(str(m["first_day"]))
    X[noon_sun(m["place_lat"], first + np.arange(len(X))) < 30] = np.nan
    P = np.full(X.shape[:2], np.nan, np.float32)
    enough = np.isfinite(X).sum(2) >= 40
    for i in range(X.shape[1]):
        P[enough[:, i], i] = np.nanmedian(X[enough[:, i], i], 1)
    B = fill(background(P, weights(m["place_lat"], m["place_lon"])))
    np.savez_compressed(f"{out}/so2_background.npz", background=B)
    X -= B[:, :, None]
    days = np.array([np.datetime64(f"{str(q)[:4]}-{str(q)[4:6]}-{str(q)[6:]}") for q in m["day"]])
    t = (days - first).astype(int)
    Y = np.full((len(t), 6, 20, 20), np.nan, np.float16)
    for p in range(X.shape[1]):
        q = np.flatnonzero(m["place"] == p)
        Y[q] = month(X[:, p], t[q]).reshape(-1, 6, 20, 20)
    np.save(f"{out}/so2_month.npy", Y)
    print("SO2 LABELS READY", Y.shape, "filled by lead", np.isfinite(Y[::7]).mean((0, 2, 3)).round(3), flush=True)
