"""30 m detail: two early clear dates of every place, read at 30 m and summed up inside each 5.5 km cell as 181 numbers
(percentiles of bands and band ratios, edges, a small land histogram made from the bands). No labels, no land-use maps.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from sources import *

FB = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
HF, HC = 3660, 320
QS = (0.02, 0.1, 0.5, 0.9, 0.98, 0.999)


def fine_stats(x, ok):
    """10 x H x H reflectance (0-1), H x H usable -> 400 cells x 181 numbers"""
    H = x.shape[1]
    p = H // 20
    cut = lambda a: a[: 20 * p, : 20 * p].reshape(20, p, 20, p).swapaxes(1, 2).reshape(400, p * p)
    m = cut(ok)
    n = m.sum(1)
    l = np.log(np.clip(x, 1e-4, 2))
    r = lambda a, b: (a - b) / np.maximum(a + b, 1e-4)
    b = {k: x[i] for i, k in enumerate(FB)}
    V = list(l) + [r(b["B8"], b["B4"]), r(b["B11"], b["B8"]), r(b["B3"], b["B11"]), l[9] - l[8], l[0] - l[2]]
    o = []
    for v in V:
        s = np.sort(np.where(m, cut(v), np.inf), 1)
        o += [
            np.where(n > 0, s[np.arange(400), np.clip((q * (n - 1)).round().astype(int), 0, p * p - 1)], np.nan)
            for q in QS
        ]
    for i in (0, 2, 6, 8, 9):  # difference to the next pixel: edges, streets, roofs
        d = np.zeros((H, H), np.float32)
        w = np.zeros((H, H), bool)
        d[:-1, :-1] = (np.abs(l[i][1:, :-1] - l[i][:-1, :-1]) + np.abs(l[i][:-1, 1:] - l[i][:-1, :-1])) / 2
        w[:-1, :-1] = ok[1:, :-1] & ok[:-1, 1:] & ok[:-1, :-1]
        w = cut(w)
        d = np.where(w, cut(d), 0)
        k = np.maximum(w.sum(1), 1)
        mu = d.sum(1) / k
        o += [
            np.where(w.any(1), mu, np.nan),
            np.where(w.any(1), np.sqrt(np.maximum((d * d).sum(1) / k - mu * mu, 0)), np.nan),
        ]
    c = (
        np.digitize(V[10], (0, 0.2, 0.4, 0.6)) * 16
        + np.digitize(V[6], (np.log(0.1), np.log(0.2), np.log(0.3))) * 4
        + np.digitize(V[11], (-0.2, 0, 0.1))
    )
    c = cut(c)
    h = np.zeros((400, 80), np.float32)
    np.add.at(h, (np.repeat(np.arange(400), p * p)[m.ravel()], c.ravel()[m.ravel()]), 1)
    hot = cut((b["B12"] > b["B11"]) & (b["B12"] > 0.3))
    k = np.maximum(n, 1)
    O = np.concatenate([np.stack(o, 1), h / k[:, None], ((hot & m).sum(1) / k)[:, None]], 1).astype(np.float32)
    O[n < 0.2 * p * p] = np.nan
    return O


def fine_place(job):
    os.environ.update(ENV)
    i, tile, days, coarse, out, stop = job
    import rasterio
    from rasterio.enums import Resampling

    try:
        if time.time() > stop:
            return tile, "time limit"
        I = {int(q["day"]): q for q in history_items(tile, 10**6)}
        R = []
        note = []
        for d, ref in zip(days, coarse):
            if len(R) == 2 or d not in I:
                continue
            it = I[d]
            Z = {}
            try:
                for H, how in ((HF, Resampling.average), (HC, Resampling.average)):
                    with rasterio.open("/vsicurl/" + it["href"]["SCL"]) as f:
                        ok = np.isin(f.read(1, out_shape=(H, H), resampling=Resampling.nearest), (4, 5, 6, 7))
                    x = np.zeros((10, H, H), np.float32)

                    def rd(k):
                        with rasterio.open("/vsicurl/" + it["href"][FB[k]]) as f:
                            x[k] = f.read(1, out_shape=(H, H), resampling=how)

                    with ThreadPoolExecutor(5) as ex:
                        list(ex.map(rd, range(10)))
                    ok &= (x > 0).all(0)
                    x = x / 1e4 - (0.1 if it["base"] >= 4 and not it["offset"] else 0)
                    if H == HF:
                        now = float(np.median(x[0][::12, ::12][ok[::12, ::12]]))
                        sh = (
                            0.1 if now - ref > 0.06 else -0.1 if now - ref < -0.06 else 0.0
                        )  # the stored set is already repaired: use it as the reference for the 0.1 offset
                    Z[H] = fine_stats(np.maximum(x - sh, 1e-4), ok)
                    del x
                R.append((d, Z[HF], Z[HC]))
                note.append((d, round(now - ref, 3), sh))
            except Exception as e:
                note.append((d, repr(e)[:90]))
        if not R:
            return tile, f"nothing readable {note[:2]}"
        np.savez_compressed(
            f"{out}/fine_{i}.npz",
            day=np.array([r[0] for r in R]),
            F=np.stack([r[1] for r in R]).astype(np.float16),
            C=np.stack([r[2] for r in R]).astype(np.float16),
        )
        return tile, dict(tile=tile, dates=len(R), note=note)
    except Exception:
        import traceback

        return tile, traceback.format_exc()[-500:]


def fine_main(out, shard, shards, hours, only=None):
    import glob
    from concurrent.futures import as_completed

    t0 = time.time()
    D = os.path.dirname(sorted(glob.glob("/kaggle/input/**/P1_X.npy", recursive=True))[0])
    z = np.load(D + "/meta.npz")
    J = []
    M = {
        p: (np.load(f"{D}/P{p}_C.npy", mmap_mode="r"), np.load(f"{D}/P{p}_X.npy", mmap_mode="r"))
        for p in np.unique(z["part"])
    }
    for i in only or range(shard, 499, shards):
        K = np.flatnonzero((z["place"] == i) & ~z["unsure"])
        K = K[np.argsort(z["day"][K])][:24]
        q = z["part"][K[0]]
        a = z["row"][K]
        clear = np.array([float((M[q][0][r] >= 12).mean()) for r in a])
        g = np.argsort(-np.round(clear, 1), kind="stable")[:5]
        ref = []
        for k in g:
            v = np.asarray(M[q][1][a[k], 1], np.float32)
            ref.append(float(np.median(v[v > 0])) / 4e4)
        J.append((i, str(z["place_tile"][i]), [int(z["day"][K[k]]) for k in g], ref, out, t0 + hours * 3600))
    log(len(J), "places in this part")
    ok = 0
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(fine_place, j) for j in J])):
            t, r = f.result()
            ok += isinstance(r, dict)
            if k < 6 or k % 20 == 0 or not isinstance(r, dict):
                log(k + 1, t, r, round((time.time() - t0) / 60, 1), "min")
    log("done", ok, "of", len(J), "places", round((time.time() - t0) / 60, 1), "min")


def fine_pick(day, X, C):
    """two clear dates out of the earliest quarter (about two years, as for the first 499 places), best first; dates whose blue is .06 off the others are left out (possible offset mistake)"""
    n = max(5, int(np.ceil(len(day) / 4)))
    K = np.argsort(day)[:n]
    b = np.array([float(np.median(v[v > 0])) / 4e4 if (v > 0).any() else np.nan for v in X[K, 1].astype(np.float32)])
    clear = np.array([float((C[k] >= 12).mean()) for k in K])
    ok = np.abs(b - np.nanmedian(b)) < 0.06
    g = [i for i in np.argsort(-np.round(clear, 1), kind="stable") if ok[i]][:5]
    return [int(day[K[i]]) for i in g], [float(b[i]) for i in g]


def fine_more(out, hours):
    """the same reading for the new places, from the i_<tile>.npz of one image job"""
    import glob
    from concurrent.futures import as_completed

    t0 = time.time()
    J = []
    for f in sorted(glob.glob("/kaggle/input/**/i_*.npz", recursive=True)):
        z = np.load(f)
        t = os.path.basename(f)[2:-4]
        d, r = fine_pick(z["day"], z["X"], z["C"])
        J.append((t, t, d, r, out, t0 + hours * 3600))
    log(len(J), "places in this part")
    assert len(J) > 300
    ok = one = 0
    with ProcessPoolExecutor(4) as ex:
        for k, f in enumerate(as_completed([ex.submit(fine_place, j) for j in J])):
            t, r = f.result()
            ok += isinstance(r, dict)
            one += isinstance(r, dict) and r["dates"] < 2
            if k < 4 or k % 25 == 0 or not isinstance(r, dict):
                log(k + 1, t, r, round((time.time() - t0) / 60, 1), "min")
    log("done", ok, "of", len(J), "places, with only one date", one, round((time.time() - t0) / 60, 1), "min")
