#!/usr/bin/env python3
"""s2_dynamic.py - surface reflectance and indices per Sentinel-5P cell for every 5-day window 2019-2026, with a gap-fill (look-ahead) audit.
Band order verified in the report (section 5b): B2 B3 B4 B5 B6 B7 B8 B11 B12. A pixel whose (B8, B12) pair repeats EXACTLY in another window
is treated as filled, not observed, and masked before averaging."""
import glob, os, sys, time, numpy as np, rasterio
from concurrent.futures import ThreadPoolExecutor
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
NAMES = ["B2", "B4", "B8", "B11", "B12", "NDVI", "EVI", "NDRE", "NDMI", "NDBI", "MNDWI", "BSI", "NBR", "NBR2", "ALBEDO"]

def indices(b):
    B2, B3, B4, B5, B6, B7, B8, B11, B12 = b; nd = lambda x, y: (x - y) / np.maximum(x + y, 1e-4)
    return np.stack([B2, B4, B8, B11, B12, nd(B8, B4), np.clip(2.5 * (B8 - B4) / np.maximum(B8 + 6 * B4 - 7.5 * B2 + 1, .1), -1, 2), nd(B8, B5), nd(B8, B11), nd(B11, B8),
                     nd(B3, B11), nd(B11 + B4, B8 + B2), nd(B8, B12), nd(B11, B12), .356 * B2 + .130 * B4 + .373 * B8 + .085 * B11 + .072 * B12 - .0018])

def main(out):
    s2 = sorted(glob.glob("/kaggle/input/**/s2_2*.tif", recursive=True)); s5 = sorted(glob.glob("/kaggle/input/**/s5p_2*.tif", recursive=True))
    dates = [os.path.basename(f)[4:12] for f in s5]; at = {d: i for i, d in enumerate(dates)}
    with rasterio.open(s5[0]) as r: T5, H, W = r.transform, 123, 95; log("s5p", r.shape, r.crs)
    with rasterio.open(s2[0]) as r:
        T2, h, w = r.transform, *r.shape; log("s2", r.count, r.shape, r.crs, r.dtypes[0], r.nodata); x = r.read(); log("band medians", np.nanmedian(np.where(x == 0, np.nan, x), (1, 2)).round(3))
    jj, ii = np.meshgrid(np.arange(w), np.arange(h)); lon = T2.c + (jj + .5) * T2.a; lat = T2.f + (ii + .5) * T2.e
    c, r_ = np.floor((lon - T5.c) / T5.a).astype(int), np.floor((lat - T5.f) / T5.e).astype(int); inside = ((c >= 0) & (c < W) & (r_ >= 0) & (r_ < H)).ravel()
    cell = (r_ * W + c).ravel()[inside]; P = inside.sum(); n = len(s2); log(f"{n} S2 windows, {len(dates)} S5P windows, {P} pixels")
    B = np.zeros((n, 9, P), np.int16); K = np.zeros((n, P), np.uint64)
    def rd(k):
        with rasterio.open(s2[k]) as r: x = r.read(list(range(1, 10))).astype(np.float32).reshape(9, -1)[:, inside]
        ok = np.isfinite(x).all(0) & (x[6] > 0) & (x[:7] > 0).any(0)
        K[k] = np.where(ok, (x[6].view(np.uint32).astype(np.uint64) << np.uint64(32)) | x[8].view(np.uint32).astype(np.uint64), 0); B[k] = np.where(ok, np.clip(x * 10000, 0, 30000), 0)
    with ThreadPoolExecutor(4) as ex: list(ex.map(rd, range(n)))
    log("read")
    dup, consec = np.zeros((n, P), bool), np.zeros(n)
    for a in range(0, P, 50000):
        k = K[:, a:a + 50000]; o = np.argsort(k, 0, kind="stable"); s = np.take_along_axis(k, o, 0); e = (s[1:] == s[:-1]) & (s[1:] > 0)
        d = np.zeros_like(s, bool); d[1:] |= e; d[:-1] |= e; q = np.zeros_like(d); np.put_along_axis(q, o, d, 0); dup[:, a:a + 50000] = q
    valid = K > 0; mon = np.array([int(os.path.basename(f)[7:9]) for f in s2]); yr = np.array([int(os.path.basename(f)[3:7]) for f in s2])
    print("AUDIT month: valid share | share of valid that repeats exactly in another window | equals previous window | equals next | exact linear interpolation of neighbours")
    b8 = B[:, 6].astype(np.int32); lin = np.zeros((n, P), bool); lin[1:-1] = (np.abs(2 * b8[1:-1] - b8[:-2] - b8[2:]) <= 2) & valid[1:-1] & valid[:-2] & valid[2:] & (np.abs(b8[2:] - b8[:-2]) > 40)
    pe, ne = np.zeros((n, P), bool), np.zeros((n, P), bool); pe[1:] = (K[1:] == K[:-1]) & valid[1:]; ne[:-1] = pe[1:]
    for m in range(1, 13):
        g = mon == m; v = valid[g].sum(); print(f"  {m:2d}  {valid[g].mean():.3f} | {dup[g].sum() / v:.3f} | {pe[g].sum() / v:.3f} | {ne[g].sum() / v:.3f} | {lin[g].sum() / v:.3f}")
    for y in np.unique(yr): print(f"  {y}: windows {(yr == y).sum()}, valid {valid[yr == y].mean():.3f}, repeated {dup[yr == y].sum() / valid[yr == y].sum():.3f}")
    # window-to-window noise: real 5-day scenes jump (haze, cloud edges); filled series are smooth
    ok = valid[1:] & valid[:-1]; print("median |dB8| between consecutive windows by month:", {m: int(np.median(np.abs(b8[1:] - b8[:-1])[(mon[1:] == m)][ok[mon[1:] == m]][::97])) for m in range(1, 13)})
    X = np.full((len(dates), len(NAMES), H * W), np.nan, np.float32); C = np.zeros((len(dates), H * W), np.float32); tot = np.bincount(cell, minlength=H * W)
    use = valid & ~dup
    for k in range(n):
        d = os.path.basename(s2[k])[3:11]
        if d not in at: continue
        u = use[k]; f = indices(B[k][:, u].astype(np.float32) / 10000); cn = np.bincount(cell[u], minlength=H * W); C[at[d]] = cn / np.maximum(tot, 1)
        for j in range(len(NAMES)): X[at[d], j] = np.where(cn >= 8, np.bincount(cell[u], f[j], H * W) / np.maximum(cn, 1), np.nan)
    print("cell coverage by month after masking:", {m: round(float(np.isfinite(X[[int(q[4:6]) == m for q in dates], 5]).mean()), 2) for m in range(1, 13)})
    np.savez_compressed(out, X=X.astype(np.float16), C=C.astype(np.float16), names=NAMES, dates=dates); log("saved", os.path.getsize(out) // 1e6, "MB")

if __name__ == "__main__": main("/kaggle/working/s2_dynamic.npz")
