"""Step 3 (CPU, about 2 h): the second half of Model 1. LightGBM on single 5.5 km cells, with the same Sentinel-2 numbers, the
same sun numbers and the same held-out places as the networks. Model 1 = average of the networks and this model."""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import GAS, LEADS, OUT, PAST_DAYS, PAST_LEAST, TMP, copy_to_local, dates, day_length, load_meta, log
from common import log_cells, noon_height, part_file, part_names, random_split, to_scale

CELLS = 20  # cells drawn from every image
ROWS = 400000  # training rows, drawn so that every place counts about the same
N_IN = 79  # 15 bands x (cell, 5 x 5 cells around, whole image, own past median, difference to it) + 4 sun numbers


def around(a, r=2):
    """mean of the (2r+1)^2 cells around each cell"""
    p = lambda q: np.cumsum(np.cumsum(np.pad(q, ((0, 0), (0, 0), (r + 1, r), (r + 1, r))), -1), -2)
    w = 2 * r + 1
    g = lambda c: c[..., w:, w:] - c[..., :-w, w:] - c[..., w:, :-w] + c[..., :-w, :-w]
    f = np.isfinite(a)
    return g(p(np.where(f, a, 0))) / np.maximum(g(p(f.astype(np.float64))), 1e-9)


def table_of_place(i):
    """rows: inputs, 18 answers, cell, image, place"""
    warnings.simplefilter("ignore")
    z = load_meta()
    K = np.where(z["place"] == i)[0]
    p, a, b = int(z["part"][K[0]]), z["row"][K[0]], z["row"][K[-1]] + 1
    L = log_cells(np.load(part_file(p, "X"), mmap_mode="r")[a:b])
    W, G = around(L).astype(np.float32), np.nanmean(L, (2, 3))
    Y = to_scale(np.array(np.load(part_file(p, "Y"), mmap_mode="r")[a:b]).astype(np.float32))
    d = dates(z["day"][K])
    t = (d - np.datetime64(str(z["first_day"]))).astype(int)
    for q, lead in enumerate(LEADS):  # no answer before the first day of Sentinel-5P
        Y[t + lead + (1 if lead == 0 else 3) <= 0, q] = np.nan
    g, o, lat = np.random.default_rng(i), [], z["place_lat"][i]
    year_mean = noon_height(lat, np.arange(1, 366)).mean()
    for n in range(len(K)):
        if z["unsure"][K[n]]:
            continue
        c = np.where(np.isfinite(L[n, 0].ravel()))[0]
        if len(c) < CELLS:
            continue
        c = g.choice(c, CELLS, replace=False)
        h = np.where((d < d[n]) & (d >= d[n] - np.timedelta64(PAST_DAYS, "D")))[0]
        H = np.full((15, CELLS), np.nan, np.float32)
        if len(h) >= PAST_LEAST:
            H = np.nanmedian(L[h].reshape(len(h), 15, 400)[:, :, c], 0)
        doy = int((d[n] - d[n].astype("datetime64[Y]")).astype(int)) + 1
        trend = day_length(lat, doy + 5) - day_length(lat, doy - 5)
        sun = [z["sun"][K[n]], day_length(lat, doy), trend, noon_height(lat, doy) - year_mean]
        x = L[n].reshape(15, 400)[:, c]
        same = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], CELLS, 1)
        inputs = [x, W[n].reshape(15, 400)[:, c], same(G[n]), H, x - H, same(sun)]
        answers = [Y[n].reshape(18, 400)[:, c]]
        o.append(np.concatenate(inputs + answers + [c[None], same([K[n], i])]).T.astype(np.float32))
    return np.concatenate(o) if o else np.zeros((0, N_IN + 21), np.float32)


def even(place, rows, n):
    """about n rows, every place counts the same (up to what it has)"""
    c = np.bincount(place[rows])
    w = np.minimum(1, (n / max((c > 0).sum(), 1)) / np.maximum(c, 1))[place[rows]]
    return rows[np.random.default_rng(0).random(len(rows)) < w]


def simple_model():
    import lightgbm as lgb

    names = ["meta.npz", "meta_new.npz", "so2_month.npy", "fine_old.npy", "fine_new.npy", "fine_days.npz"]
    copy_to_local(names + part_names("XY"))
    z = load_meta()
    with ProcessPoolExecutor(4) as ex:
        A = np.concatenate(list(ex.map(table_of_place, range(len(z["place_tile"])), chunksize=4)))
    cell, row, place = (A[:, k].astype(int) for k in (-3, -2, -1))
    so2 = np.load(f"{TMP}/so2_month.npy", mmap_mode="r")
    old = np.flatnonzero(row < len(so2))  # rows of the first 499 places: the only ones that are scored
    assert (old == np.arange(len(old))).all()
    A[old, N_IN + 1 : N_IN + 18 : 3] = np.clip(
        np.asarray(so2).reshape(-1, 6, 400)[row[old], :, cell[old]].astype(np.float32) / 150, -12, 12
    )
    detail = np.concatenate([np.load(f"{TMP}/fine_{k}.npy") for k in ("old", "new")]).astype(np.float32)
    days = np.load(f"{TMP}/fine_days.npz")
    days = np.concatenate([days["old"], days["new"]])
    n = np.isfinite(detail).sum(1)
    detail = np.where(n > 0, np.nansum(detail, 1) / np.maximum(n, 1), np.nan).astype(np.float32)
    last = np.where(days.max(1) > 0, days.max(1), 99999999)
    log("rows", len(A), "of which scored", len(old))

    def inputs(i, with_detail):
        if not with_detail:
            return A[i, :N_IN]
        f = detail[place[i], cell[i]].copy()
        f[z["day"][row[i]] <= last[place[i]]] = np.nan
        return np.concatenate([A[i, :N_IN], f], 1)

    P = np.full((len(old), 18), np.nan, np.float32)
    for j in range(18):
        y, no2 = A[:, N_IN + j], j % 3 == 0  # the 30 m detail only helps NO2
        for fold in range(5):
            train_places, test_places = random_split(z, fold)
            tr = np.flatnonzero(np.isin(place, train_places))
            te = np.flatnonzero(np.isin(place, test_places) & np.isfinite(y))
            q = even(place, tr[np.isfinite(y[tr])], ROWS)
            lo, hi = np.percentile(y[q], (0.2, 99.8))
            m = lgb.LGBMRegressor(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=47,
                min_child_samples=300,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.5,
                reg_lambda=5,
                n_jobs=4,
                seed=0,
                verbose=-1,
            )
            P[te, j] = m.fit(inputs(q, no2), np.clip(y[q], lo, hi)).predict(inputs(te, no2))
        t = y[old]
        r = 1 - np.nansum((t - P[:, j]) ** 2) / np.nansum((t - np.nanmean(t)) ** 2)
        log(f"{GAS[j % 3]} {LEADS[j // 3]} days: R2 at never-seen places {r:.3f}")
        answers = A[old, N_IN : N_IN + 18]
        np.savez(f"{OUT}/simple.npz", row=row[old], cell=cell[old], place=place[old], y=answers, pred=P)
    log("SIMPLE MODEL DONE")
