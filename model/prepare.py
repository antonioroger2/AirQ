"""Step 1 (CPU, about 10 min): what does each place normally look like?
For every image: median and spread of the place's own images from the 3 years strictly BEFORE it. Also the 30 m detail table.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import OUT, PAST_DAYS, PAST_LEAST, TMP, copy_to_local, dates, load_meta, log, log_cells
from common import part_file, part_names, sun_inputs


def history(L, d, use, days=PAST_DAYS, least=PAST_LEAST):
    """L: dates x bands x 20 x 20. Median and spread of the usable images of the last `days`, never the image itself"""
    med, sd, n = np.full(L.shape, np.nan, np.float32), np.full(L.shape, np.nan, np.float32), np.zeros(len(d), int)
    for i in range(len(d)):
        h = np.where((d < d[i]) & (d >= d[i] - np.timedelta64(days, "D")) & use)[0]
        n[i] = len(h)
        if len(h) >= least:
            med[i], sd[i] = np.nanmedian(L[h], 0), np.nanstd(L[h], 0)
    return med, sd, n


def history_of_place(i):
    warnings.simplefilter("ignore")
    z = load_meta()
    K = np.where(z["place"] == i)[0]
    a, b = z["row"][K[0]], z["row"][K[-1]] + 1
    assert b - a == len(K) and np.all(np.diff(z["day"][K]) > 0)
    L = log_cells(np.load(part_file(int(z["part"][K[0]]), "X"), mmap_mode="r")[a:b])
    med, sd, n = history(L, dates(z["day"][K]), ~z["unsure"][K])
    for f, v in (("h_med", med), ("h_std", sd)):
        np.load(f"{OUT}/{f}.npy", mmap_mode="r+")[K[0] : K[-1] + 1] = v
    return K, n


def detail_table(old, new, days):
    """places x 181 x 20 x 20: mean of the two 30 m images; and the day after which it may be used"""
    A = np.concatenate([old, new]).astype(np.float32)
    d = np.concatenate([days["old"], days["new"]])
    n = np.isfinite(A).sum(1)
    F = np.where(n > 0, np.nansum(A, 1) / np.maximum(n, 1), np.nan)
    F[np.isnan(F).any(2)] = np.nan
    F = F.transpose(0, 2, 1).reshape(len(F), 181, 20, 20).astype(np.float16)
    return F, np.where(d.max(1) > 0, d.max(1), 99999999)


def prepare():
    copy_to_local(["meta.npz", "meta_new.npz", "fine_old.npy", "fine_new.npy", "fine_days.npz"] + part_names("X"))
    z = load_meta()
    N = len(z["day"])
    assert np.all(np.diff(z["place"]) >= 0)
    for f in ("h_med", "h_std"):
        np.lib.format.open_memmap(f"{OUT}/{f}.npy", "w+", np.float16, (N, 15, 20, 20)).flush()
    n_past = np.zeros(N, np.int16)
    with ProcessPoolExecutor(4) as ex:
        for K, n in ex.map(history_of_place, range(len(z["place_tile"])), chunksize=4):
            n_past[K] = n
    np.savez(f"{OUT}/prep.npz", n_past=n_past, sun=sun_inputs(z["sun"], z["place_lat"][z["place"]], z["day"]))
    F, last = detail_table(*(np.load(f"{TMP}/{f}") for f in ("fine_old.npy", "fine_new.npy", "fine_days.npz")))
    np.save(f"{OUT}/fine_mean.npy", F)
    np.save(f"{OUT}/fine_last.npy", last)
    log("PREPARED", N, "images | past images per image, median", np.median(n_past))
