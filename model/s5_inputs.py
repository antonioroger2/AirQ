"""Model 2 inputs (CPU, about 10 min), for every image of all 2,016 places.
s5_today.npy      images x 9 x 20 x 20: today's NO2, SO2, CO | mean of the last 30 days, today included | share of those
                  days with a reading. On the training scale. Never a later day.
so2_tomorrow.npy  images x 2 x 20 x 20: SO2 answers for 5 and 15 days, from TOMORROW to lead + 15 days."""

import datetime as dt
import glob
import os

import numpy as np

from pack_first import log
from pack_new import FIRST, join_blocks, medians, weights_to
from so2 import background, fill, noon_sun

SC = [lambda v: np.arcsinh(v / 10), lambda v: v / 150, lambda v: (v - 32) / 10]


def s5_maps(X, t, days=30):
    """X days x 3 x 400 (nan = none), t image days -> images x 9 x 400"""
    f = np.isfinite(X)
    z = np.zeros((1, *X.shape[1:]))
    S, N = np.concatenate([z, np.cumsum(np.where(f, X, 0), 0, dtype=float)]), np.concatenate(
        [z, np.cumsum(f, 0, dtype=float)]
    )
    ok = (t >= 0) & (t < len(X))
    e = np.clip(t + 1, 0, len(X))
    a = np.maximum(e - days, 0)
    n = N[e] - N[a]
    m = np.where(n > 0, (S[e] - S[a]) / np.maximum(n, 1), np.nan)
    now = X[np.clip(t, 0, len(X) - 1)]
    o = np.concatenate(
        [np.stack([np.clip(SC[g](v[:, g]), -12, 12) for g in range(3)], 1) for v in (now, m)] + [n / days], 1
    ).astype(np.float32)
    o[~ok, :6] = np.nan
    o[~ok, 6:] = 0
    return o


def tomorrow(x, t, least=5):
    """x days x 400 corrected SO2 -> images x 2 x 400, days 1 .. lead+15 after the image"""
    h = np.isfinite(x)
    z = np.zeros((1, x.shape[1]))
    S, N = np.concatenate([z, np.cumsum(np.where(h, x, 0), 0, dtype=float)]), np.concatenate(
        [z, np.cumsum(h, 0, dtype=float)]
    )
    o = []
    for l in (5, 15):
        a, b = np.clip(t + 1, 0, len(x)), np.clip(t + l + 16, 0, len(x))
        n = N[b] - N[a]
        o.append(np.where((n >= least) & (t >= 0)[:, None], (S[b] - S[a]) / np.maximum(n, 1), np.nan))
    return np.stack(o, 1).astype(np.float32)


def s5_place(a):
    out, tmp, old, i, li, K, day, lat, files, rows = a
    D = np.array((OLD_DAYS[:, i] if old else np.load(f"{tmp}/daily_new.npy", mmap_mode="r")[li]), np.float32)
    D = D.reshape(len(D), 3, 400)
    raw = D[:, [0, 2]].copy()
    ds = np.datetime64(FIRST) + np.arange(len(D))
    B = OLD_BACK[:, i] if old else np.load(f"{tmp}/background.npy", mmap_mode="r")[:, li]
    n = min(len(B), len(D))
    D = D[:n]
    D[noon_sun([lat], ds[:n])[:, 0] < 30, 1] = np.nan
    D[:, 1] -= B[:n, None]
    t = np.array([(dt.datetime.strptime(str(d), "%Y%m%d").date() - FIRST).days for d in day])
    A = s5_maps(D, t)
    T = tomorrow(D[:, 1], t)
    np.load(f"{out}/s5_today.npy", mmap_mode="r+")[K] = A.reshape(-1, 9, 20, 20)
    np.load(f"{out}/so2_tomorrow.npy", mmap_mode="r+")[K] = T.reshape(-1, 2, 20, 20)
    bad = 0.0
    if i % 5 == 0:  # today's reading must equal the stored same-day answer: proves that the days line up
        y = np.asarray(np.load(files, mmap_mode="r")[rows], np.float32)[:, 0][:, [0, 2]].reshape(len(t), 2, 400)
        ok = (t >= 0) & (t < n)
        w = raw[np.clip(t, 0, n - 1)]
        assert np.array_equal(np.isfinite(y[ok]), np.isfinite(w[ok])), (old, i, "other days have readings")
        bad = float(np.nanmax(np.abs(y[ok] - w[ok]), initial=0)) if ok.any() else 0.0
    return bad, np.isfinite(A[:, :6]).mean((0, 2)), np.isfinite(T).mean((0, 2)), len(t)


def prep_final(out, tmp, inp="/kaggle/input", workers=4):
    global OLD_DAYS, OLD_BACK
    import warnings
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    warnings.simplefilter("ignore")
    G = lambda q: sorted(glob.glob(f"{inp}/**/{q}", recursive=True))
    os.makedirs(tmp, exist_ok=True)
    a, b = np.load(G("meta.npz")[0]), np.load(G("meta_new.npz")[0])
    a, b = dict(a), dict(b)
    L = G("more_labels_*.npz")
    names = [str(t) for t in np.load(L[0])["tiles"]]
    T = b["place_tile"].astype(str)
    assert set(T) <= set(names)
    D = join_blocks(L, names, f"{tmp}/daily_new.npy")
    nd = D.shape[1]
    del D
    OLD_DAYS = np.concatenate([np.asarray(v) for v in np.array_split(np.load(G("daily.npy")[0], mmap_mode="r"), 20)])
    OLD_BACK = np.load(G("so2_background.npz")[0])["background"]
    days = np.datetime64(FIRST) + np.arange(len(OLD_DAYS))
    n0 = len(a["place_lat"])
    log("old days", OLD_DAYS.shape)
    PO = np.concatenate(
        [
            medians(
                np.asarray(OLD_DAYS[q : q + 200, :, 1], np.float32).reshape(-1, n0, 400),
                a["place_lat"],
                days[q : q + 200],
            )
            for q in range(0, len(OLD_DAYS), 200)
        ]
    )
    li = np.array([names.index(t) for t in T])
    B = fill(background(PO, weights_to(b["place_lat"], b["place_lon"], a["place_lat"], a["place_lon"])))
    full = np.full((max(nd, len(B)), len(names)), np.nan, np.float32)
    full[: len(B), li] = B
    full[len(B) :, li] = B[-1:]
    np.save(f"{tmp}/background.npy", full)
    log("clean-air level filled", round(float(np.isfinite(B).mean()), 3))
    N0, N1 = len(a["day"]), len(b["day"])
    [
        np.lib.format.open_memmap(f"{out}/{f}.npy", "w+", np.float16, (N0 + N1, c, 20, 20)).flush()
        for f, c in (("s5_today", 9), ("so2_tomorrow", 2))
    ]
    J = []
    for old, z, off, tag in ((True, a, 0, "P"), (False, b, N0, "N")):
        for i in range(len(z["place_tile"])):
            q = np.flatnonzero(z["place"] == i)
            J.append(
                (
                    out,
                    tmp,
                    old,
                    i,
                    0 if old else int(li[i]),
                    q + off,
                    z["day"][q],
                    float(z["place_lat"][i]),
                    G(f"{tag}{int(z['part'][q[0]])}_Y.npy")[0],
                    z["row"][q],
                )
            )
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        R = list(ex.map(s5_place, J, chunksize=8))
    w = np.array([r[3] for r in R], float)
    av = lambda k, s: np.average([r[k] for r in R[s]], axis=0, weights=w[s]).round(3).tolist()
    for t, s in (("old", slice(0, n0)), ("new", slice(n0, None))):
        log(
            t,
            "places: filled today NO2 SO2 CO | 30 days NO2 SO2 CO",
            av(1, s),
            "| SO2 answers from tomorrow, 5 and 15 days",
            av(2, s),
            "| CHECK today against the stored same-day answer, largest difference",
            round(max(r[0] for r in R[s]), 3),
        )
    assert max(r[0] for r in R) < 0.6
    log("S5 INPUTS READY", N0 + N1)
