"""Joins images and answers into parts P1, P2, ... that are opened from disk (np.load mmap_mode='r'), so memory stays almost empty.
P<k>_X.npy  dates x 15 x 80 x 80 uint16, reflectance x 40000, 0 = missing   |  P<k>_S.npy spread of log inside 5.5 km cells x 10000  |  P<k>_C.npy clear pixels of 16  |  P<k>_E.npy MODIS 0-255 (x .002 + .49, 0 = missing)
P<k>_Y.npy  dates x 6 leads x 3 gases x 20 x 20 float16 (umol/m2, umol/m2, mmol/m2): same day, then 5-day means centred 5, 15, 30, 60, 120 days later. LABELS ONLY.
meta.npz    per date: part, row, place, day, sun, unsure (True = brightness may be 0.1 off, better not used); per place: tile, country, kind, lat, lon, plant MW (country, position, kind and plants are for splitting and scoring, never an input)
daily.npy   days x places x 3 x 20 x 20 float16: every S5P day, to make any other lead. LABELS ONLY.
SO2 CHANGES IN THE SATELLITE PRODUCT ITSELF: noise and level drop to about half from about November 2024 on, and for part of December 2023. NO2 and CO do not.
meta.npz noise = days x 3 (NO2, SO2, CO): half the 16-84 % spread over all places that day, to weight SO2 or bring the periods to one scale.
"""

import datetime as dt, glob, os, time, numpy as np

log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
LEADS = [0, 5, 15, 30, 60, 120]
LIMIT_GB = 4.0


def join(M, C):
    """weighted mean of overlapping pieces"""
    M, C = [np.nan_to_num(m.astype(np.float32)) * c for m, c in zip(M, C)], C
    n = sum(c.astype(np.int32) for c in C)
    return np.where(n > 0, sum(M) / np.maximum(n, 1), np.nan)


def leads(D, C, i):
    """D days x 3 x 20 x 20 (nan = none), C passes; the six targets of day i"""
    o = np.full((6, *D.shape[1:]), np.nan, np.float32)
    for k, l in enumerate(LEADS):
        a, b = (i, i + 1) if l == 0 else (i + l - 2, i + l + 3)
        if a >= len(D) or b <= 0:
            continue  # after the last or before the first S5P day: no label (a negative end would average almost all days)
        x, f = D[max(a, 0) : b], np.isfinite(D[max(a, 0) : b])
        n = f.sum(0)
        o[k] = np.where(n > 0, np.where(f, x, 0).sum(0) / np.maximum(n, 1), np.nan)
    return o


def noise(DY):
    """days x 3: half the 16-84 % spread over all places"""
    o = np.full((len(DY), 3), np.nan, np.float32)
    for i in range(len(DY)):
        for g in range(3):
            v = np.asarray(DY[i, :, g], np.float32)
            v = v[np.isfinite(v)]
            if len(v) > 500:
                a, b = np.percentile(v, (16, 84))
                o[i, g] = (b - a) / 2
    return o


def repaired(q):
    """rows of a repair file to use. An image noted 'offset already removed' is never overruled: sun glint on sea lifts all bands alike and looks like an offset (18LTM, 40RDN)"""
    return ~(q["subtract"] & ~q["was"])


def unsure(files):
    """(tile, day) where the repair could not tell whether the offset is still there"""
    import ast, csv

    return {
        (r["tile"], int(d))
        for f in files
        for r in csv.DictReader(open(f))
        if r.get("unclear", "").startswith("[")
        for d, _ in ast.literal_eval(r["unclear"])
    }


def main(out="/kaggle/working", need=None):
    F = {os.path.basename(f)[2:-4]: f for f in sorted(glob.glob("/kaggle/input/**/i_*.npz", recursive=True))}
    W = {}
    for f in sorted(glob.glob("/kaggle/input/**/w_*.npz", recursive=True)):
        W.setdefault(os.path.basename(f)[2:-4], f)
    R = {os.path.basename(f)[2:-4]: f for f in sorted(glob.glob("/kaggle/input/**/e_*.npz", recursive=True))}
    log(len(R), "places with refilled thermal data")
    FX = {os.path.basename(f)[2:-4]: f for f in glob.glob("/kaggle/input/**/f_*.npz", recursive=True)}
    nfx = 0
    un = unsure(glob.glob("/kaggle/input/**/fix_index.csv", recursive=True))
    glint = []
    log(len(FX), "places with corrected images")
    L = [np.load(f) for f in sorted(glob.glob("/kaggle/input/**/labels_*.npz", recursive=True))]
    names = [str(t) for t in L[0]["tiles"]]
    f0 = min(dt.date.fromisoformat(str(z["first"])) for z in L)
    off = [(dt.date.fromisoformat(str(z["first"])) - f0).days for z in L]
    T = [t for t in names if t in F]
    log(len(T), "places with images;", len(L), "label parts")
    got = (len(T), len(R), len(L))
    assert need is None or got == need, f"pieces missing: places, refilled, label parts = {got}, expected {need}"
    nd = max(o + z["C"].shape[0] for o, z in zip(off, L))
    DY = np.lib.format.open_memmap(f"{out}/daily.npy", "w+", np.float16, (nd, len(names), 3, 20, 20))
    DY[:] = np.nan
    CN = np.zeros((nd, len(names)), np.uint8)  # parts are joined one after the other, so only one is in memory
    prev, ninf = None, 0
    for o, z in sorted(zip(off, L), key=lambda q: q[0]):
        M, C = z["M"], z["C"]
        inf = np.isinf(M)
        M[inf], C[inf] = np.nan, 0
        ninf += int(inf.sum())
        assert [str(t) for t in z["tiles"]] == names
        b = o + len(M)
        if prev is not None:
            po, pM, pC = prev
            k = po + len(pM) - o
            if k > 0:
                M[:k] = join([pM[-k:], M[:k]], [pC[-k:], C[:k]])
        DY[o:b] = M
        prev = (o, M[-3:].copy(), C[-3:].copy())
        prev = (b - 3, prev[1], prev[2])
        del M, C
        log("labels to day", b)
    log("label values too large to store, now marked missing:", ninf)
    early = [sum(int(d) < int(f0.strftime("%Y%m%d")) for d in np.load(F[t])["day"]) for t in T]
    log(
        "images taken before the first S5P day (no same-day label):",
        sum(early),
        "in",
        sum(e > 0 for e in early),
        "places",
    )
    n = [np.load(F[t])["day"].shape[0] for t in T]
    gb = 15 * 6400 * 2 / 1e9
    part, cur, acc = [], 1, 0
    for q in n:
        if acc and (acc + q) * gb > LIMIT_GB:
            cur, acc = cur + 1, 0
        part.append(cur)
        acc += q
    sh = dict(
        X=((15, 80, 80), np.uint16),
        S=((15, 20, 20), np.uint16),
        C=((80, 80), np.uint8),
        E=((3, 80, 80), np.uint8),
        Y=((6, 3, 20, 20), np.float16),
    )
    th = []
    me = {k: [] for k in ("part", "row", "place", "day", "sun", "unsure")}
    pl = {k: [] for k in ("tile", "country", "kind", "lat", "lon", "plant_mw")}
    for p in range(1, cur + 1):
        I = [i for i in range(len(T)) if part[i] == p]
        N = sum(n[i] for i in I)
        H = {k: np.lib.format.open_memmap(f"{out}/P{p}_{k}.npy", "w+", d, (N, *s)) for k, (s, d) in sh.items()}
        a = 0
        for i in I:
            t = T[i]
            z = np.load(F[t])
            b = a + n[i]
            w = np.load(W[t])
            D = np.array(DY[:, names.index(t)], np.float32)
            for k in "XSC":
                H[k][a:b] = z[k]
            us = np.zeros(n[i], bool)
            if t in FX:
                q = np.load(FX[t])
                u = repaired(q)
                glint += [int(d) // 10000 for d in q["day"][~u]]
                us = np.isin(z["day"], [d for d, w0 in zip(q["day"], q["was"]) if w0 and (t, int(d)) in un])
                q = {k: q[k][u] for k in ("day", "X", "S", "C")}
                j = np.searchsorted(z["day"], q["day"])
                assert np.array_equal(z["day"][j], q["day"]), t
                for k in "XSC":
                    H[k][a + j] = q[k]
                nfx += len(j)
            e = np.load(R[t]) if t in R else z
            assert np.array_equal(e["day"], z["day"]), t
            H["E"][a:b] = e["E"]
            th.append((t, float(e["E"].any((1, 2, 3)).mean())))
            H["Y"][a:b] = np.stack(
                [leads(D, None, (dt.datetime.strptime(str(d), "%Y%m%d").date() - f0).days) for d in z["day"]]
            )
            for k, v in dict(
                part=[p] * n[i], row=range(a, b), place=[i] * n[i], day=z["day"], sun=z["sun"], unsure=us
            ).items():
                me[k] += list(v)
            for k, v in dict(
                tile=t,
                country=str(w["country"]),
                kind=str(w["kind"]),
                lat=float(z["lat"]),
                lon=float(z["lon"]),
                plant_mw=w["P"],
            ).items():
                pl[k].append(v)
            a = b
        [h.flush() for h in H.values()]
        log(
            "part",
            p,
            len(I),
            "places",
            N,
            "dates; labels filled",
            {l: round(float(np.isfinite(H["Y"][::20, k, 0]).mean()), 2) for k, l in enumerate(LEADS)},
        )
        del H
    log(
        "images replaced by the offset repair:",
        nfx,
        "| kept as they were because the file says already removed, by year:",
        {y: glint.count(y) for y in sorted(set(glint))},
        "| marked unsure:",
        int(np.sum(me["unsure"])),
    )
    assert need is None or (nfx > 0 and un)
    log(
        "dates with thermal data:",
        round(float(np.mean([q for _, q in th])), 3),
        "| places with none (sea):",
        [t for t, q in th if q == 0],
    )
    DY.flush()
    ns = noise(DY)
    fl = np.array([[np.isfinite(DY[i, :, g]).mean() for g in range(3)] for i in range(0, len(DY))])
    log(
        "days with no NO2/SO2/CO at all:",
        (fl == 0).sum(0).tolist(),
        [str(f0 + dt.timedelta(int(i))) for i in np.where((fl == 0).any(1))[0]][:20],
    )
    np.savez_compressed(
        f"{out}/meta.npz",
        noise=ns,
        **{k: np.array(v) for k, v in me.items()},
        **{"place_" + k: np.array(v) for k, v in pl.items()},
        first_day=str(f0),
        daily_tiles=names,
        leads=LEADS,
        bands=["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "B1raw", "B9raw", "B10raw"],
    )
    open(f"{out}/README.md", "w").write(__doc__)
    y = np.array(me["day"]) // 10000
    log(
        "dates per year",
        {int(k): int((y == k).sum()) for k in np.unique(y)},
        "| median dates a place",
        int(np.median(n)),
        "|",
        len(set(pl["country"])),
        "countries",
    )
    log(
        "total",
        len(y),
        "dates",
        round(sum(os.path.getsize(f) for f in glob.glob(out + "/*.np?")) / 1e9, 2),
        "GB in",
        cur,
        "parts",
    )
    g = np.random.default_rng(0)
    t0 = time.time()
    H = {p: np.load(f"{out}/P{p}_X.npy", mmap_mode="r") for p in range(1, cur + 1)}
    for _ in range(50):
        [H[me["part"][k]][me["row"][k]].astype(np.float32) for k in g.integers(0, len(y), 64)]
    log(
        "random batches of 64:",
        round(50 / (time.time() - t0), 1),
        "a second; all finite dates have pixels:",
        all((H[me["part"][k]][me["row"][k]][0] > 0).any() for k in g.integers(0, len(y), 300)),
    )
