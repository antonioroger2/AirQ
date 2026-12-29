"""For some images the archive's note 'the 0.1 offset of the 2022+ processing is already removed' is wrong.
Every image with that note, and every image whose whole spectrum sits 0.1 off, is read again WITHOUT any correction; the right
choice is the one closest to the place's other dates. Writes f_<tile>.npz: day, X, S, C, subtract, was."""

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from sources import *
from images import shrink


def spectrum(X):
    return np.array([[np.median(b[b > 0]) if (b > 0).any() else np.nan for b in x[:12]] for x in X]) / 4e4


def off(v, ref):
    return [float(np.nanmean(np.abs(v - q))) for q in (ref, np.maximum(ref - 0.1, 1e-4), ref + 0.1)]


def reference(V, k, doubt):
    """typical spectrum of the 24 nearest dates that are not in doubt"""
    n = np.array(
        [
            i
            for i in np.argsort(np.abs(np.arange(len(V)) - k), kind="stable")
            if i != k and i not in doubt and np.isfinite(V[i]).all()
        ][:24],
        int,
    )
    return np.median(V[n], 0) if len(n) >= 3 else None


def choose(raw, ref):
    """raw: median spectrum as in the file. True = the offset is still in it and must be removed. Second value: how clear the choice is (0 = clear, 1 = no difference)"""
    a, b = np.abs(np.maximum(raw - 0.1, 2.5e-5) - ref).mean(), np.abs(raw - ref).mean()
    return bool(a < b), float(min(a, b) / max(a, b, 1e-9))


def dark(M, c):
    """share of clear pixels with a corrected band under 0.05. With the 0.1 offset still in the file that needs a true reflectance under -0.05, which only a stray pixel has;
    0.095 was too high a limit: water and shadow come out slightly negative, so they pass it with the offset still there (17PLK, 17RNM, 28SCB early 2022)
    """
    ok = c >= 4
    return float((((M[:12] < 2000) & (M[:12] > 0)).any(0) & ok).sum() / max(ok.sum(), 1))


def decide(raw, ref, low, base, noted):
    """raw spectrum as in the file, low = dark(): over 1 % proves the offset is gone"""
    near, amb = choose(raw, ref)
    if base < 4 or low > 0.01:
        return False, 0.0  # processing before 4.00 has no offset; values under it prove it is gone
    return (near if noted else near and amb < 0.3), amb


def doubtful(V, items, day):
    """dates to read again: noted 'offset still in the file', or spectrum .1 off"""
    A = {k for k, d in enumerate(day) if (i := items.get(str(d))) and i["base"] >= 4 and not i["offset"]}
    B = set()
    for k in range(len(V)):
        r = reference(V, k, A)
        if r is not None and np.isfinite(V[k]).all():
            d = off(V[k], r)
            B |= {k} if min(d[1:]) < 0.5 * d[0] else set()
    return A, B - A


def fix_tile(job):
    os.environ.update(ENV)
    f, out, stop = job
    t = os.path.basename(f)[2:-4]
    try:
        if time.time() > stop:
            return dict(tile=t, error="time limit")
        z = np.load(f)
        X, C, day = z["X"], z["C"], z["day"]
        V = spectrum(X)
        I = {i["day"]: i for i in history_items(t, 10**6)}
        A, B = doubtful(V, I, day)
        Q = sorted(A | B)
        r = dict(tile=t, dates=len(day), noted=len(A), only_seen=len(B), gone=sum(str(d) not in I for d in day))
        idx = l1c_index(t) if Q else {}
        O = []

        def one(k):
            i = I.get(str(day[k]))
            ref = reference(V, k, A | B)
            if i is None or ref is None or i["day"] not in idx:
                return k, None, "no image or no reference"
            for n in range(4):
                try:
                    x, s, *_ = world_scene({**i, "offset": True}, idx[i["day"]])
                    break  # offset=True: nothing is removed from the 12 corrected bands
                except Exception as e:
                    err = repr(e)[:100]
                    time.sleep(3 * 2**n)
            else:
                return k, None, err
            M, _, c = shrink(x, s)
            low = dark(M, c)
            noted = bool(i["base"] >= 4 and not i["offset"])
            sub, amb = decide(spectrum(M[None])[0], ref, low, i["base"], noted)
            if sub:
                x[:12] = np.where(x[:12] > 0, np.clip(x[:12].astype(np.int32) - 1000, 1, 30000), 0)
            M, S, c = shrink(x, s)
            return k, (M, S, c), (sub, amb, noted, low)

        with ThreadPoolExecutor(8) as ex:
            R = list(ex.map(one, Q))
        ok = [q for q in R if q[1] is not None]
        r["failed"] = [(int(day[k]), e) for k, g, e in R if g is None]
        r["same_choice"] = sum(e[0] == e[2] for _, g, e in ok)
        r["changed"] = [int(day[k]) for k, g, e in ok if e[0] != e[2]]
        r["unclear"] = [(int(day[k]), round(e[1], 2)) for k, g, e in ok if e[1] > 0.6]
        r["same_choice_not_identical"] = [
            int(day[k])
            for k, g, e in ok
            if e[0] == e[2] and not (np.array_equal(g[0], X[k]) and np.array_equal(g[2], C[k]))
        ]
        r["clear_pixels_differ"] = [int(day[k]) for k, g, e in ok if not np.array_equal(g[2], C[k])]
        W = V.copy()
        for k, g, e in ok:
            W[k] = spectrum(g[0][None])[0]
        A2, B2 = doubtful(W, {}, day)
        r["still_off"] = [int(day[k]) for k in sorted(B2)]
        r["changed_still_off"] = [
            (int(day[k]), bool(e[0]), round(e[3], 3)) for k, g, e in ok if e[0] != e[2] and k in B2
        ]
        r["left_in_without_proof"] = [
            (int(day[k]), round(e[3], 3), round(e[1], 2)) for k, g, e in ok if e[2] and not e[0] and e[3] <= 0.01
        ]
        if ok:
            np.savez_compressed(
                f"{out}/f_{t}.npz",
                day=day[[k for k, *_ in ok]],
                X=np.stack([g[0] for _, g, _ in ok]),
                S=np.stack([g[1] for _, g, _ in ok]),
                C=np.stack([g[2] for _, g, _ in ok]),
                subtract=np.array([e[0] for *_, e in ok]),
                was=np.array([e[2] for *_, e in ok]),
                dark=np.array([e[3] for *_, e in ok]),
            )
        return r
    except Exception:
        import traceback

        return dict(tile=t, error=traceback.format_exc()[-300:])


def fix_main(out, hours, only=None):
    import glob, pandas as pd
    from concurrent.futures import as_completed

    t0 = time.time()
    F = sorted(glob.glob("/kaggle/input/**/i_*.npz", recursive=True))
    F = [f for f in F if not only or os.path.basename(f)[2:-4] in only]
    log(len(F), "places")
    R = []
    with ProcessPoolExecutor(4) as ex:
        for n, f in enumerate(as_completed([ex.submit(fix_tile, (f, out, t0 + hours * 3600)) for f in F])):
            r = f.result()
            R.append(r)
            if n < 4 or n % 50 == 0 or "error" in r:
                log(n + 1, r)
    s = lambda c: sum(len(r[c]) if isinstance(r.get(c), list) else r.get(c, 0) for r in R)
    pd.DataFrame(R).to_csv(f"{out}/fix_index.csv", index=False)
    log(
        "read again:",
        s("noted"),
        "noted +",
        s("only_seen"),
        "seen in the spectrum, of",
        s("dates"),
        "dates; changed",
        s("changed"),
        "| kept",
        s("same_choice"),
        "of which not identical",
        s("same_choice_not_identical"),
        "| unclear",
        s("unclear"),
        "| clear pixels differ",
        s("clear_pixels_differ"),
        "| still off",
        s("still_off"),
        "| changed and still off",
        s("changed_still_off"),
        "| noted, not subtracted, no dark pixels",
        s("left_in_without_proof"),
        "| failed",
        s("failed"),
        [r["failed"][:1] for r in R if r.get("failed")][:3],
        "| places with errors",
        sum("error" in r for r in R),
    )
    y = [str(d)[:4] for r in R for d in r.get("changed", [])]
    log("done; changed by year", {k: y.count(k) for k in sorted(set(y))}, round((time.time() - t0) / 60, 1), "min")
