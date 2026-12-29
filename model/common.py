"""Shared by all model steps: paths, the two data sets as one, sun numbers, label scale, held-out splits."""

import glob
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

INPUT = os.environ.get("AIRQ_INPUT", "/kaggle/input")  # searched with all its subfolders
OUT = os.environ.get("AIRQ_OUT", "/kaggle/working")
TMP = os.environ.get("AIRQ_TMP", "/tmp/airq")  # fast local disk

LEADS = [0, 5, 15, 30, 60, 120]  # days ahead
GAS = ["NO2", "SO2", "CO"]
N_BANDS = 15  # B1 B2 B3 B4 B5 B6 B7 B8 B8A B9 B11 B12 (surface reflectance), then B1 B9 B10 (raw)
LAND = [2, 3, 4, 5, 6, 7, 8, 10, 11]  # bands of the land branch: no blue, no raw bands
BLUE = [0, 1, 12]
PAST_DAYS, PAST_LEAST = 1095, 3  # a place's own past images: last 3 years, at least 3 of them
NEW_PART = 100  # part files of the new places get the numbers 101, 102, ...

T0 = time.time()


def log(*a):
    print(f"{(time.time() - T0) / 60:6.1f} min", *a, flush=True)


# ---------- files ----------
def find(name):
    f = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert f, f"{name} not found under {INPUT}: is its job attached?"
    return f[0]


def copy_to_local(names):
    """Kaggle's network disk is slow for small reads: copy to the local disk first, several files at once"""
    os.makedirs(TMP, exist_ok=True)
    src = {n: find(n) for n in names}
    need, free, t = sum(os.path.getsize(f) for f in src.values()), shutil.disk_usage(TMP).free, time.time()
    if free < need * 1.1:
        log("not enough local disk: reading from the network disk")
        for n, f in src.items():
            if not os.path.exists(f"{TMP}/{n}"):
                os.symlink(f, f"{TMP}/{n}")
        return

    def one(n):
        with open(src[n], "rb", buffering=0) as a, open(f"{TMP}/{n}", "wb") as b:
            shutil.copyfileobj(a, b, 64 << 20)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, names))
    log("copied", round(need / 1e9, 1), "GB at", round(need / 1e6 / (time.time() - t)), "MB a second")


def part_names(letters):
    """part files of both sets: P<k>_X.npy = first 499 places, N<k>_X.npy = new places"""
    f = glob.glob(f"{INPUT}/**/[PN][0-9]*_[XSCY].npy", recursive=True)
    return sorted({os.path.basename(q) for q in f if q[-5] in letters})


def part_file(p, letter):
    return f"{TMP}/P{p}_{letter}.npy" if p < NEW_PART else f"{TMP}/N{p - NEW_PART}_{letter}.npy"


def load_meta():
    """the notes of both sets as one; the new places follow the first 499"""
    a, b = np.load(f"{TMP}/meta.npz"), np.load(f"{TMP}/meta_new.npz")
    n = len(a["place_tile"])
    assert str(a["first_day"]) == str(b["first_day"])
    assert not set(a["place_tile"].astype(str)) & set(b["place_tile"].astype(str))
    z = dict(noise=a["noise"], first_day=a["first_day"], n_old=n)
    for k in ("row", "day", "sun", "unsure"):
        z[k] = np.concatenate([a[k], b[k]])
    z["part"] = np.r_[a["part"], b["part"] + NEW_PART]
    z["place"] = np.r_[a["place"], b["place"] + n]
    for k in ("tile", "country", "kind", "lat", "lon"):
        first = a["place_" + k].astype(b["place_" + k].dtype if k in ("lat", "lon") else str)
        z["place_" + k] = np.concatenate([first, b["place_" + k]])
    return z


# ---------- date and sun ----------
def dates(day):
    return np.array([np.datetime64(f"{str(q)[:4]}-{str(q)[4:6]}-{str(q)[6:]}") for q in day])


def declination(doy):
    return np.radians(-23.44 * np.cos(2 * np.pi * (doy + 10) / 365.25))


def noon_height(lat, doy):
    la, de = np.radians(lat), declination(doy)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de)))


def day_length(lat, doy):
    return 24 / np.pi * np.arccos(np.clip(-np.tan(np.radians(lat)) * np.tan(declination(doy)), -1, 1))


def sun_inputs(sun, lat, day):
    """sun height at the overpass, day length, its trend, noon sun against the yearly mean; about -1..1.
    Latitude enters the model only through these four numbers."""
    d = dates(day)
    doy = (d - d.astype("datetime64[Y]")).astype(int) + 1
    year_mean = noon_height(np.asarray(lat)[:, None], np.arange(1, 366)[None]).mean(1)
    return np.stack(
        [
            np.nan_to_num(np.asarray(sun, float), nan=50.0) / 45 - 1,
            (day_length(lat, doy) - 12) / 4,
            (day_length(lat, doy + 5) - day_length(lat, doy - 5)) / 0.5,
            (noon_height(lat, doy) - year_mean) / 20,
        ],
        1,
    ).astype(np.float32)


# ---------- pixels and labels ----------
def to_cells(x, f):
    """n x c x 80 x 80 -> n x c x 20 x 20, mean of the filled pixels"""
    s = lambda a: a.reshape(*a.shape[:-2], 20, 4, 20, 4).sum((-3, -1))
    k = s(f.astype(np.float32))
    return np.where(k > 0, s(np.where(f, x, 0)) / np.maximum(k, 1), np.nan)


def log_cells(X):
    """stored reflectance (x 40000, 0 = missing) -> mean log reflectance of each 5.5 km cell"""
    X = X.astype(np.float32)
    return to_cells(np.log(np.maximum(X, 1) / 4e4), X > 0).astype(np.float32)


def to_scale(Y, xp=np):
    """umol/m2, umol/m2, mmol/m2 -> the scale used for training AND for all scores. Y: dates x leads x 3 x 20 x 20"""
    return xp.stack([xp.arcsinh(Y[:, :, 0] / 10), Y[:, :, 1] / 150, (Y[:, :, 2] - 32) / 10], 2).clip(-12, 12)


# ---------- held-out places ----------
def distance_km(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return 6371 * np.arccos(np.clip(v @ v.T, -1, 1))


SEED, RANDOM_KM, RANDOM_SUM = 2026, 150, "868ebbafbaebf6ed"  # drawn once, before any result


def random_groups(n):
    """five random groups of whole places, listed in places/held_out_random.csv"""
    g = np.random.default_rng(SEED).permutation(n) % 5
    h = hashlib.sha256(g.astype(np.int8).tobytes()).hexdigest()[:16]
    assert n != 499 or h == RANDOM_SUM, f"not the documented draw: {h}"
    return g


def random_split(z, fold):
    """test: one fifth of the first 499 places. Training: all other places, old and new, more than 150 km from every
    test place (an image is 110 km wide, so no ground is shared)"""
    n = z["n_old"]
    g = random_groups(n)
    D = distance_km(z["place_lat"], z["place_lon"])
    te = np.flatnonzero(g == fold)
    far = D[:, te].min(1) > RANDOM_KM
    return np.r_[np.flatnonzero((g != fold) & far[:n]), n + np.flatnonzero(far[n:])], te


def country_groups(country):
    """five groups of whole countries with about the same number of places"""
    c = np.asarray(country).astype(str)
    u, n = np.unique(c, return_counts=True)
    size, group = np.zeros(5), {}
    for q in sorted(np.random.default_rng(0).permutation(len(u)), key=lambda q: -n[q]):
        k = int(np.argmin(size))
        group[u[q]] = k
        size[k] += n[q]
    return np.array([group[q] for q in c])


def country_split(z, fold, km=250):
    """test: the first-set places of whole countries. Training: places of OTHER countries, more than 250 km away"""
    n, c = z["n_old"], z["place_country"].astype(str)
    te = np.flatnonzero(country_groups(c[:n]) == fold)
    D = distance_km(z["place_lat"], z["place_lon"])
    tr = np.flatnonzero(~np.isin(c, c[te]) & (D[:, te].min(1) > km))
    assert not set(c[tr]) & set(c[te])
    return tr, te


def split(z, kind, fold):
    if kind == "all":  # the version to deploy: every place is trained on, so it has no test score
        return np.arange(len(z["place_tile"])), np.array([], int)
    return country_split(z, fold) if kind == "country" else random_split(z, fold)
