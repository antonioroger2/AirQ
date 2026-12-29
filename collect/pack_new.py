"""Joins the new places (training only) into one set with the same layout as the first 499 places."""

import datetime as dt
import glob
import os

import numpy as np

from pack_first import LEADS, LIMIT_GB, leads, log, repaired, unsure
from so2 import background, dist, fill, month, noon_sun

PLACES = open("places/new_places.csv").read()
README = """The bigger set: about 1,500 new places x 25 dates, in the same layout as airq-world-series, so both can be opened together. The first 499 places are NOT changed and stay the test places.
N1_X.npy ... N<k>_E.npy  as P<k>_* of airq-world-series (15 Sentinel-2 layers, spread, clear pixels, MODIS)
N<k>_Y.npy   dates x 6 leads x 3 gases x 20 x 20 float16. NO2, CO: same day, then 5-day means 5, 15, 30, 60, 120 days later. SO2: corrected 31-day means (as so2_month.npy of the first set). LABELS ONLY.
meta_new.npz per date: part, row, place (0 = first new place), day, sun, unsure; per place: tile, country, kind, lat, lon (for splitting and scoring, never an input)
fine_new.npy / fine_old.npy  places x 2 early dates x 400 cells x 181 numbers from 30 m Sentinel-2 (nan = none); fine_days.npz their dates. Only for images taken AFTER both dates.
Raw daily labels stay in the kernels airq-series-more-labels-0..9 (11.5 GB, too big to repeat here)."""

FIRST = dt.date(2018, 4, 30)


def join_blocks(files, names, path):
    """the 60-day label blocks -> places x days x 3 x 20 x 20 on the local disk. Blocks overlap by two days (a satellite pass can belong to the day before or after); there the passes are averaged by their number"""
    Z = sorted(((dt.date.fromisoformat(str(np.load(f)["first"])) - FIRST).days, f) for f in files)
    assert Z[0][0] == 0
    last = np.load(Z[-1][1])
    nd = Z[-1][0] + last["C"].shape[0]
    D = np.lib.format.open_memmap(path, "w+", np.float16, (len(names), nd, 3, 20, 20))
    D[:] = np.nan
    tail, read, bad = None, [], 0
    for o, f in Z:
        z = np.load(f)
        assert [str(t) for t in z["tiles"]] == list(names), f
        M, C = z["M"].astype(np.float32), z["C"].astype(np.float32)
        q = np.isinf(M)
        bad += int(q.sum())
        C[q | np.isnan(M)] = 0
        S = np.where(C > 0, M, 0) * C
        read += [str(d) for d in z["days_read"]]
        if tail is not None:
            k = tail[0] + len(tail[1]) - o
            assert k >= 0, f"days missing before {f}"
            if k:
                S[:k] += tail[1][-k:]
                C[:k] += tail[2][-k:]
        D[:, o : o + len(S)] = np.where(C > 0, S / np.maximum(C, 1), np.nan).astype(np.float16).swapaxes(0, 1)
        tail = (o + len(S) - 2, S[-2:].copy(), C[-2:].copy())
    d = np.array(sorted(read), "datetime64[D]")
    assert (np.diff(d).astype(int) == 1).all(), "a satellite day is missing or read twice"
    D.flush()
    log("labels", D.shape, "satellite days", len(d), d[0], "to", d[-1], "| values too large, now missing:", bad)
    return D


def weights_to(lat, lon, rlat, rlon, width=4.0, near=500):
    """as so2_fix.weights, but the clean-air level of place i is taken from the 499 reference places only: both sets get the same ruler"""
    n = len(lat)
    D = dist(np.r_[lat, rlat], np.r_[lon, rlon])
    w = (
        np.exp(-0.5 * ((np.asarray(lat)[:, None] - np.asarray(rlat)[None]) / width) ** 2)
        / (D[n:, n:] < near).sum(1)[None]
    )
    w[D[:n, n:] < near] = 0
    return w


def medians(X, lat, days, need=40):
    """days x places x 400 SO2 -> daily median of each place, low sun left out"""
    X = np.where((noon_sun(lat, days) < 30)[:, :, None], np.nan, X)
    P = np.full(X.shape[:2], np.nan, np.float32)
    k = np.isfinite(X).sum(2) >= need
    for i in range(X.shape[1]):
        P[k[:, i], i] = np.nanmedian(X[k[:, i], i], 1) if k[:, i].any() else np.nan
    return P


def steps(a, b):
    """largest difference between freshly computed a and stored 16-bit b, in steps of the 16-bit format (a step is 1 above 1024 but .008 at 10); pure rounding gives at most half a step"""
    return float(
        (np.abs(a - b) / np.spacing(np.maximum(np.abs(b), 1).astype(np.float16)).astype(np.float32)).max(initial=0)
    )


def one_place(a):
    """writes one place into the part files; returns the notes"""
    import warnings

    warnings.simplefilter("ignore")
    out, tmp, i, t, li, p, r0, f, fx, e_, un, lat = a
    z = np.load(f)
    n = len(z["day"])
    b = r0 + n
    H = {k: np.load(f"{out}/N{p}_{k}.npy", mmap_mode="r+") for k in "XSCEY"}
    us = np.zeros(n, bool)
    rep = 0
    assert (np.diff(z["day"]) > 0).all(), t
    for k in "XSC":
        H[k][r0:b] = z[k]
    if fx:
        q = np.load(fx)
        u = repaired(q)
        us = np.isin(z["day"], [d for d, w0 in zip(q["day"], q["was"]) if w0 and int(d) in un])
        j = np.searchsorted(z["day"], q["day"][u])
        assert np.array_equal(z["day"][j], q["day"][u]), t
        rep = len(j)
        for k in "XSC":
            H[k][r0 + j] = q[k][u]
    e = np.load(e_)
    assert np.array_equal(e["day"], z["day"]) and not e["open"].any(), t
    H["E"][r0:b] = e["E"]
    D = np.array(np.load(f"{tmp}/daily_new.npy", mmap_mode="r")[li], np.float32)
    x = D[:, 1].reshape(len(D), 400)
    ds = np.datetime64(FIRST) + np.arange(len(D))
    x[noon_sun([lat], ds)[:, 0] < 30] = np.nan
    x -= np.load(f"{tmp}/background.npy", mmap_mode="r")[: len(D), li][:, None]
    ix = np.array([(dt.datetime.strptime(str(d), "%Y%m%d").date() - FIRST).days for d in z["day"]])
    Y = np.stack([leads(D, None, int(q)) for q in ix])
    Y[:, :, 1] = np.where((ix >= 0)[:, None, None, None], month(x, np.maximum(ix, 0)).reshape(n, 6, 20, 20), np.nan)
    H["Y"][r0:b] = Y
    return (
        i,
        z["day"],
        z["sun"],
        us,
        rep,
        float(e["E"].any((1, 2, 3)).mean()),
        np.isfinite(Y).mean((0, 3, 4)),
        float((H["X"][r0:b] > 0).mean()),
    )


def pack_more(out, tmp, need=None, workers=4, inp="/kaggle/input"):
    import csv, warnings
    from concurrent.futures import ProcessPoolExecutor

    warnings.simplefilter("ignore")
    G = lambda q: sorted(glob.glob(f"{inp}/**/{q}", recursive=True))
    by = lambda p: {os.path.basename(f)[len(p) : -4]: f for f in G(p + "*.npz")}
    os.makedirs(tmp, exist_ok=True)
    I, R, FX, L = by("i_"), by("e_"), by("f_"), G("more_labels_*.npz")
    FI = {k: v for k, v in by("fine_").items() if not k.isdigit() and k != "days"}
    FO = {int(k): v for k, v in by("fine_").items() if k.isdigit()}
    got = dict(images=len(I), thermal=len(R), blocks=len(L), fine=len(FI), fine_old=len(FO))
    log("found", got, "| repaired places", len(FX))
    assert need is None or got == need, f"expected {need}"
    assert set(I) == set(R)
    INFO = {r["tile"]: r for r in csv.DictReader(PLACES.splitlines())}
    T = sorted(I)
    un = unsure(G("fix_index.csv"))
    names = [str(t) for t in np.load(L[0])["tiles"]]
    D = join_blocks(L, names, f"{tmp}/daily_new.npy")
    nd = D.shape[1]
    del D
    m = np.load(G("meta.npz")[0])
    OD = np.load(G("daily.npy")[0], mmap_mode="r")
    assert str(m["first_day"]) == str(FIRST) and len(OD) >= nd - 1, (len(OD), nd)
    assert not set(T) & set(m["place_tile"].astype(str))
    days = np.datetime64(FIRST) + np.arange(len(OD))
    PO = np.concatenate(
        [
            medians(
                np.asarray(OD[a : a + 200, :, 1], np.float32).reshape(-1, len(m["place_lat"]), 400),
                m["place_lat"],
                days[a : a + 200],
            )
            for a in range(0, len(OD), 200)
        ]
    )
    old = fill(background(PO, weights_to(m["place_lat"], m["place_lon"], m["place_lat"], m["place_lon"])))
    ref = np.load(G("so2_background.npz")[0])["background"]
    k = np.isfinite(ref)
    assert np.array_equal(k, np.isfinite(old))
    dif = float(np.abs(old - ref)[k].max())
    log("CHECK clean-air SO2 level of the first 499 places, largest difference from the stored one:", round(dif, 4))
    assert dif < 0.05
    P = {r: (float(np.load(I[r])["lat"]), float(np.load(I[r])["lon"])) for r in T}
    la, lo = (np.array([P[t][q] if t in P else float(INFO[t][c]) for t in names]) for q, c in ((0, "lat"), (1, "lon")))
    B = fill(background(PO, weights_to(la, lo, m["place_lat"], m["place_lon"])))
    B = np.concatenate([B, np.repeat(B[-1:], max(nd - len(B), 0), 0)])
    np.save(f"{tmp}/background.npy", B)
    log("clean-air level for the new places: filled", round(float(np.isfinite(B).mean()), 3))
    n = [len(np.load(I[t])["day"]) for t in T]
    gb = 15 * 6400 * 2 / 1e9
    part, cur, acc = [], 1, 0
    for q in n:
        if acc and (acc + q) * gb > LIMIT_GB:
            cur, acc = cur + 1, 0
        part.append(cur)
        acc += q
    part, n = np.array(part), np.array(n)
    row = np.zeros(len(T), int)
    sh = dict(
        X=((15, 80, 80), np.uint16),
        S=((15, 20, 20), np.uint16),
        C=((80, 80), np.uint8),
        E=((3, 80, 80), np.uint8),
        Y=((6, 3, 20, 20), np.float16),
    )
    for p in range(1, cur + 1):
        j = np.where(part == p)[0]
        row[j] = np.r_[0, np.cumsum(n[j])[:-1]]
        [
            np.lib.format.open_memmap(f"{out}/N{p}_{c}.npy", "w+", d, (int(n[j].sum()), *s)).flush()
            for c, (s, d) in sh.items()
        ]
    J = [
        (
            out,
            tmp,
            i,
            t,
            names.index(t),
            int(part[i]),
            int(row[i]),
            I[t],
            FX.get(t),
            R[t],
            {d for q, d in un if q == t},
            P[t][0],
        )
        for i, t in enumerate(T)
    ]
    me = {c: [] for c in ("part", "row", "place", "day", "sun", "unsure")}
    rep, th, fl = 0, [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, d, s, us, r, h, f, px in ex.map(one_place, J, chunksize=4):
            for c, v in dict(
                part=[part[i]] * n[i], row=range(row[i], row[i] + n[i]), place=[i] * n[i], day=d, sun=s, unsure=us
            ).items():
                me[c] += list(v)
            rep += r
            th.append(h)
            fl.append(f)
            assert px > 0.02, T[i]
            if i % 300 == 0:
                log(i + 1, "places written")
    fl = np.mean(fl, 0)
    log("labels filled, leads", LEADS, {g: fl[:, c].round(2).tolist() for c, g in enumerate(("NO2", "SO2", "CO"))})
    assert (fl[:5] > 0.15).all()
    log(
        "images replaced by the repair",
        rep,
        "| marked unsure",
        int(np.sum(me["unsure"])),
        "| dates with thermal data",
        round(float(np.mean(th)), 3),
        "| places with none",
        [T[i] for i in range(len(T)) if th[i] == 0],
    )
    # one check on the first set with this very code: NO2 / CO and SO2 targets must equal the stored ones
    ok = G("so2_month.npy")
    if ok:
        sm, yo = np.load(ok[0], mmap_mode="r"), {
            int(p): np.load(G(f"P{p}_Y.npy")[0], mmap_mode="r") for p in np.unique(m["part"])
        }
        e1 = e2 = r1 = hi = 0.0
        for q in np.linspace(0, len(m["place_lat"]) - 1, 6).astype(int):
            K = np.flatnonzero(m["place"] == q)[::9]
            Dq = np.array(OD[:, q], np.float32)
            ix = np.array([(dt.datetime.strptime(str(d), "%Y%m%d").date() - FIRST).days for d in m["day"][K]])
            s = np.where(ix >= 0)[0]
            K, ix = K[s], ix[s]
            x = Dq[:, 1].reshape(len(Dq), 400).copy()
            x[noon_sun([m["place_lat"][q]], days)[:, 0] < 30] = np.nan
            a = month(x - old[:, q][:, None], ix).reshape(-1, 6, 20, 20)
            b = np.asarray(sm[K], np.float32)
            f = np.isfinite(a) & np.isfinite(b)
            assert np.array_equal(np.isfinite(a), np.isfinite(b))
            r1 = max(r1, steps(a[f], b[f]))
            e1 = max(e1, float(np.abs(a - b)[f].max(initial=0)))
            hi = max(hi, float(np.abs(b[f]).max(initial=0)))
            a = np.stack([leads(Dq, None, int(j)) for j in ix])[:, :, [0, 2]]
            b = np.stack([np.asarray(yo[int(m["part"][k])][int(m["row"][k])], np.float32) for k in K])[:, :, [0, 2]]
            f = np.isfinite(a) & np.isfinite(b)
            e2 = max(e2, float(np.abs(a - b)[f].max(initial=0)))
        log(
            "CHECK this code on six old places: largest difference SO2",
            round(e1, 3),
            f"= {r1:.3f} rounding steps of the 16-bit file (values up to {hi:.0f})",
            "| NO2, CO",
            round(e2, 3),
        )
        assert r1 <= 0.55 and e2 < 0.6
    Q = {}
    for nm, S, N in (
        ("new", {T.index(t): f for t, f in FI.items() if t in I}, len(T)),
        ("old", FO, len(m["place_lat"])),
    ):
        A = np.lib.format.open_memmap(f"{out}/fine_{nm}.npy", "w+", np.float16, (N, 2, 400, 181))
        A[:] = np.nan
        Q[nm] = np.zeros((N, 2), int)
        for i, f in S.items():
            z = np.load(f)
            o = np.argsort(z["day"])
            A[i, : len(o)] = z["F"][o]
            Q[nm][i, : len(o)] = z["day"][o]
        A.flush()
        log(
            "30 m detail,",
            nm,
            "places:",
            int((Q[nm][:, 0] > 0).sum()),
            "of",
            N,
            "| cells filled",
            round(float(np.isfinite(A[:, :, :, 0]).mean()), 3),
        )
    np.savez(f"{out}/fine_days.npz", **Q)
    np.savez_compressed(
        f"{out}/meta_new.npz",
        noise=m["noise"],
        first_day=str(FIRST),
        leads=LEADS,
        bands=m["bands"],
        **{c: np.array(v) for c, v in me.items()},
        place_tile=T,
        place_country=[INFO[t]["country"] for t in T],
        place_kind=[INFO[t]["kind"] for t in T],
        place_lat=[P[t][0] for t in T],
        place_lon=[P[t][1] for t in T],
    )
    open(f"{out}/README.md", "w").write(README)
    y = np.array(me["day"]) // 10000
    log(
        "dates per year",
        {int(k): int((y == k).sum()) for k in np.unique(y)},
        "| places",
        len(T),
        "| dates",
        len(y),
        "| median a place",
        int(np.median(n)),
        "| countries",
        len({INFO[t]["country"] for t in T}),
        "|",
        round(sum(os.path.getsize(f) for f in glob.glob(out + "/*.np?")) / 1e9, 2),
        "GB in",
        cur,
        "parts",
    )
    log("PACKED")
