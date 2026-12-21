#!/usr/bin/env python3
"""spectral_net.py - SpectralNet: Sentinel-2 bands in, NO2 / SO2 / CO now and 5-120 days ahead out, for places never seen in training.
INPUT  (use time) : 15 Sentinel-2 layers (all 13 bands; B1 and B9 both raw and corrected), MODIS 8.6/11/12 um emissivity (SO2 help), sun height, day of year. No Sentinel-5P, no weather, no coordinates, no country.
LABELS (training) : Sentinel-5P of the same day and 5, 15, 30, 60, 120 days later; thermal power plants (WRI) for the point-source output.
DESIGN: log(bands) -> 1x1 filters. A weighted sum of logs is a product of powers, so every band ratio or combination can be learned, none is given.
  land branch : bands without blue, where NO2 leaves no mark -> "what this land normally has"
  full branch : every band -> total. excess = total - land = more gas than the land explains -> plant probability
TEST: whole countries left out (5 folds; India with Tamil Nadu is one fold, so Neyveli is never seen). Fixed number of epochs, nothing is tuned on the test countries.
REFERENCES: season only; LightGBM on the cell's mean bands; and 'knows the place' = Sentinel-5P mean of the OTHER dates of the same cell (needs S5P, so not allowed at use time: an upper mark)."""
import glob, json, os, sys, time, math, numpy as np
SMOKE = False
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
GAS = ["NO2", "SO2", "CO"]; LEADS = [0, 5, 15, 30, 60, 120]; BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "T1", "T9", "T10"]; LAND = [2, 3, 4, 5, 6, 7, 8, 10, 11]; BLUE = [0, 1, 12]
S_ = np.array([10., 150., 10.]); O_ = np.array([0., 0., 32.])                                    # units: umol/m2, umol/m2, mmol/m2
def fwd(y): return np.stack([np.arcsinh(y[..., 0, :, :] / S_[0]), y[..., 1, :, :] / S_[1], (y[..., 2, :, :] - O_[2]) / S_[2]], -3)
def inv(z): return np.stack([np.sinh(z[..., 0, :, :]) * S_[0], z[..., 1, :, :] * S_[1], z[..., 2, :, :] * S_[2] + O_[2]], -3)
def season(day): import datetime as dt; d = np.array([dt.date(int(x) // 10000, int(x) // 100 % 100, int(x) % 100).timetuple().tm_yday for x in day]); return np.stack([np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)], 1)

def country_folds(country, k=5):
    """whole countries per fold, equal numbers of tiles; India alone in fold 0"""
    u, n = np.unique(country, return_counts=True); f = {"IND": 0}; size = np.zeros(k); size[0] = 1e9
    for c, m in sorted(zip(u, n), key=lambda q: (-q[1], q[0])):
        if c != "IND": j = int(np.argmin(size)); f[c] = j; size[j] += m
    return np.array([f[c] for c in country])

def near_test(lat, lon, te, km=250):
    """tiles too close to a test tile (across a border) are not trained on"""
    d = np.hypot((lat[:, None] - lat[te][None]) * 111, (lon[:, None] - lon[te][None]) * 111 * np.cos(np.radians(lat))[:, None]); return (d < km).any(1)

def load(tmp):
    F = sorted(glob.glob("/kaggle/input/**/w_*.npz", recursive=True)); seen, M = set(), []
    for f in F:
        t = os.path.basename(f)[2:-4]
        if t not in seen: seen.add(t); M.append(f)
    n = [np.load(f)["day"].shape[0] for f in M]; N = sum(n); X = np.lib.format.open_memmap(f"{tmp}/X.npy", "w+", np.uint16, (N, 15, 320, 320)); E = np.zeros((N, 3, 80, 80), np.float16); Y = np.zeros((N, 6, 3, 20, 20), np.float32); meta = {k: [] for k in ("tile", "country", "kind", "lat", "lon")}; day, sun, tid, P, G = [], [], [], [], np.zeros((N, 20, 20), np.float32); a = 0
    for t, f in enumerate(M):
        z = np.load(f); b = a + n[t]; x = z["X"]; ok = np.isin(z["scl"], (4, 5, 6, 7)) & (x > 0).all(1); x = np.where(ok[:, None], x, 0); X[a:b] = x; G[a:b] = ok.reshape(n[t], 20, 16, 20, 16).mean((2, 4)); E[a:b] = z["E"]; y = z["Y"].astype(np.float64) * np.array([1e6, 1e6, 1e3])[None, None, :, None, None]; Y[a:b] = fwd(y); P.append(z["P"]); day += list(z["day"]); sun += list(z["sun"]); tid += [t] * n[t]; meta["tile"].append(os.path.basename(f)[2:-4]); a = b
        for k in ("country", "kind"): meta[k].append(str(z[k]))
        for k in ("lat", "lon"): meta[k].append(float(z[k]))
    X.flush(); D = dict(E=E, Y=np.clip(Y, -12, 12), G=G, P=np.array(P), day=np.array(day), tid=np.array(tid), aux=np.column_stack([season(day), np.nan_to_num(np.array(sun, float), nan=50) / 45 - 1]).astype(np.float32), **{k: np.array(v) for k, v in meta.items()}); np.savez(f"{tmp}/D.npz", **D)
    log(len(M), "tiles", N, "scenes", len(set(meta["country"])), "countries; label coverage", np.isfinite(Y).mean((0, 1, 3, 4)).round(2)); return D

def net():
    import torch, torch.nn as nn, torch.nn.functional as F
    class Block(nn.Module):
        def __init__(s, c, k=7, d=1, drop=.1): super().__init__(); s.a = nn.Conv2d(c, c, k, padding=d * (k // 2), dilation=d, groups=c); s.n = nn.GroupNorm(1, c); s.b = nn.Conv2d(c, 3 * c, 1); s.c = nn.Conv2d(3 * c, c, 1); s.g = nn.Parameter(torch.full((1, c, 1, 1), .1)); s.d = nn.Dropout2d(drop)
        def forward(s, x): return x + s.d(s.g * s.c(F.gelu(s.b(s.n(s.a(x))))))
    class Enc(nn.Module):
        def __init__(s, cin, w=(48, 96, 160)):
            super().__init__(); s.ratio = nn.Conv2d(cin, 64, 1); s.mix = nn.Sequential(nn.GELU(), nn.Conv2d(64, 64, 1), nn.GELU(), nn.Conv2d(64, w[0], 1))      # per-pixel functions of the bands
            s.d1 = nn.Sequential(nn.Conv2d(2 * w[0], w[1], 4, 4), Block(w[1]), Block(w[1])); s.d2 = nn.Sequential(nn.Conv2d(w[1], w[2], 4, 4), Block(w[2]), Block(w[2])); s.px = nn.Conv2d(2 * w[0], w[2], 1); s.ctx = nn.Sequential(Block(w[2], 5), Block(w[2], 5, 2), Block(w[2], 5, 3)); s.gl = nn.Conv2d(w[2], w[2], 1)
        def forward(s, x, m):
            h = s.mix(s.ratio(x)) * m; p = lambda k: F.avg_pool2d(h, k) / F.avg_pool2d(m, k).clamp(min=.05)
            dev = lambda k: (F.avg_pool2d(h * h, k) / F.avg_pool2d(m, k).clamp(min=.05) - p(k) ** 2).clamp(min=0).add(1e-4).sqrt(); z = s.d2(s.d1(torch.cat([h, m.expand_as(h)], 1))) + s.px(torch.cat([p(16), dev(16)], 1)); return s.ctx(z + s.gl(z.mean((2, 3), keepdim=True)))
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.land, s.full = Enc(len(LAND)), Enc(15 + 6); c = 160; mk = lambda i, o: nn.Sequential(nn.Conv2d(i + 3, 128, 1), nn.GELU(), nn.Dropout2d(.1), nn.Conv2d(128, o, 1)); s.hl, s.hf, s.hp = mk(c, 36), mk(2 * c, 36), nn.Sequential(nn.Conv2d(2 * c + 3 + 18, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))
        def forward(s, x, m, e, aux):
            a = aux[:, :, None, None].expand(-1, -1, 20, 20); u = s.land(x[:, LAND], m); v = s.full(torch.cat([x, F.interpolate(e, scale_factor=4)], 1), m); l = s.hl(torch.cat([u, a], 1)).view(-1, 2, 6, 3, 20, 20); f = torch.cat([u.detach(), v, a], 1); d = s.hf(f).view(-1, 2, 6, 3, 20, 20)
            tot = torch.stack([l[:, 0].detach() + d[:, 0], d[:, 1]], 1); return l, tot, s.hp(torch.cat([f, d[:, 0].flatten(1, 2)], 1))[:, 0]                        # total = land + excess
    return Net()

def prep(X, E, ms, dev, aug=None, blue_from=None):
    import torch
    x = torch.from_numpy(X.astype(np.int32)).to(dev, non_blocking=True).float() / 1e4; m = (x[:, :1] > 0).float(); lx = torch.log(x.clamp(min=1e-4))
    if blue_from is not None: b = torch.from_numpy(blue_from.astype(np.int32)).to(dev).float() / 1e4; k = (b[:, :1] > 0) & (m > 0); m = k.float(); lx[:, BLUE] = torch.log(b[:, BLUE].clamp(min=1e-4))
    lx = (lx - ms[0]) / ms[1] * m; e = torch.from_numpy(E.astype(np.float32)).to(dev); em = torch.isfinite(e).float(); e = torch.cat([(torch.nan_to_num(e) - .96) / .015 * em, em], 1)
    if aug is not None: r, f = aug; T = lambda q: torch.rot90(q.flip(-1) if f else q, r, (-2, -1)); return T(lx), T(m), T(e), T
    return lx, m, e, None

def nll(o, y, w):
    """Gaussian likelihood, variance-weighted so that noisy cells do not stop the mean from learning"""
    import torch
    mu, lv = o[:, 0], o[:, 1].clamp(-6, 6); k = torch.isfinite(y) * w[:, None, None]; y = torch.nan_to_num(y); l = .5 * ((y - mu) ** 2 * torch.exp(-lv) + lv) * torch.exp(.5 * lv.detach()); return ((l * k).sum((0, 3, 4)) / k.sum((0, 3, 4)).clamp(min=1)).mean()

def _locks(tmp): import torch; return [open(f"{tmp}/gpu{k}", "w") for k in range(max(torch.cuda.device_count(), 1))]
def _grab(f):
    import fcntl
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return True
    except OSError: return False

def train_fold(job):
    fold, gpu, tmp, epochs, bs, seed = job; import fcntl; lk = next((f for f in _locks(tmp) if _grab(f)), None); gpu = int(lk.name[-1]) if lk else gpu; import torch
    torch.manual_seed(seed + fold); torch.backends.cudnn.benchmark = True; dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"; D = dict(np.load(f"{tmp}/D.npz")); X = np.load(f"{tmp}/X.npy", mmap_mode="r"); tid = D["tid"]; cf = country_folds(D["country"]); te_t = cf == fold; tr_t = ~te_t & ~near_test(D["lat"], D["lon"], te_t); tr, te = np.flatnonzero(tr_t[tid]), np.flatnonzero(te_t[tid]); g = np.random.default_rng(seed + fold)
    if not len(te) or len(tr) < 4: return fold, None
    smp = X[np.sort(g.choice(tr, min(200, len(tr)), replace=False))][:, :, ::8, ::8].astype(np.float32) / 1e4; ok = smp[:, 0] > 0; l = np.log(np.maximum(smp.transpose(0, 2, 3, 1)[ok], 1e-4)); ms = [torch.tensor(v, dtype=torch.float32, device=dev)[None, :, None, None] for v in (l.mean(0), l.std(0) + 1e-3)]
    n = net().to(dev); opt = torch.optim.AdamW(n.parameters(), 1.5e-3, weight_decay=.05); st = max(len(tr) // bs, 1); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=st * epochs + 1, pct_start=.1); sc = torch.amp.GradScaler("cuda", enabled=dev != "cpu"); W = (D["G"] > .3).astype(np.float32); pl = (D["P"] >= 500).astype(np.float32); kp = D["kind"] != "random"; t0 = time.time()
    from concurrent.futures import ThreadPoolExecutor; rd = ThreadPoolExecutor(2); fetch = lambda i: (i, X[i])
    for ep in range(epochs):
        n.train(); o = g.permutation(tr)[:st * bs].reshape(st, -1); L = []; q = [rd.submit(fetch, np.sort(i)) for i in o[:3]]
        for k in range(st):
            i, xb = q.pop(0).result(); q += [rd.submit(fetch, np.sort(o[k + 3]))] if k + 3 < st else []
            x, m, e, T = prep(xb, D["E"][i], ms, dev, aug=(int(g.integers(4)), bool(g.integers(2)))); y = T(torch.from_numpy(D["Y"][i]).to(dev)); w = T(torch.from_numpy(W[i]).to(dev)); p = T(torch.from_numpy(pl[tid[i]]).to(dev)); a = torch.from_numpy(D["aux"][i]).to(dev)
            if g.random() < .5: x = x + torch.randn(len(i), 1, 1, 1, device=dev) * .1 * m                                                              # overall brightness must not identify a scene
            with torch.amp.autocast("cuda", enabled=dev != "cpu"): ld, tt, pp = n(x, m, e, a)
            pc = torch.nn.functional.binary_cross_entropy_with_logits(pp.float(), p, weight=w * (1 + 30 * p), reduction="sum") / w.sum().clamp(min=1); loss = nll(ld.float(), y, w) + nll(tt.float(), y, w) + .3 * pc
            opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); sc.step(opt); sc.update(); sch.step(); L.append(float(loss.detach()))
        if ep % 5 == 0 or ep == epochs - 1: log(f"fold {fold} epoch {ep} loss {np.nanmean(L):.3f} {time.time() - t0:.0f}s")
    n.eval(); wr = np.array([(lambda c: c[np.argmin(np.minimum(np.abs(D["aux"][c, 0] - D["aux"][i, 0]) + np.abs(D["aux"][c, 1] - D["aux"][i, 1]), 9))] if len(c) else i)(np.flatnonzero((tid == tid[i]) & (np.arange(len(tid)) != i))) for i in te]); R = {}
    with torch.no_grad():
        for tag in ("total", "wrong day", "wrong day, blue only", "no 8.6 um"):
            A = [[], [], [], [], []]
            for s in range(0, len(te), bs):
                i, j = te[s:s + bs], wr[s:s + bs]; x, m, e, _ = prep(X[j if tag == "wrong day" else i], D["E"][j if tag == "wrong day" else i] if tag != "no 8.6 um" else np.full_like(D["E"][i], np.nan), ms, dev, blue_from=X[j] if "blue" in tag else None)
                with torch.amp.autocast("cuda", enabled=dev != "cpu"): ld, tt, pp = n(x, m, e, torch.from_numpy(D["aux"][i]).to(dev))
                for a, v in zip(A, (tt[:, 0], tt[:, 1], ld[:, 0], pp.sigmoid(), ld[:, 1])): a.append(v.float().cpu().numpy())
            A = [np.concatenate(a) for a in A]; R[tag] = A[0]
            if tag == "total": R.update(lv=A[1], land=A[2], plant=A[3])
    torch.save(dict(model=n.state_dict(), mean=ms[0].cpu(), std=ms[1].cpu(), fold=fold, test_countries=sorted(set(D["country"][te_t]))), f"{tmp}/spectral_fold{fold}.pt"); np.savez(f"{tmp}/pred{fold}.npz", te=te, **R); log("fold", fold, "done", len(tr), "train", len(te), "test"); return fold, len(te)

def cellmeans(X, G):
    out = np.zeros((len(X), 400, 15), np.float32)
    for a in range(0, len(X), 32): x = X[a:a + 32].astype(np.float32) / 1e4; m = (x[:, :1] > 0).astype(np.float32); r = lambda q: q.reshape(len(x), -1, 20, 16, 20, 16).mean((3, 5)); v = r(np.log(np.maximum(x, 1e-4)) * m) / np.maximum(r(m), 1e-3); out[a:a + 32] = v.reshape(len(x), 15, 400).transpose(0, 2, 1)
    return out

def references(D, X, trees=250):
    """season only, LightGBM on the cell's bands (plus tile mean), and the S5P mean of the other dates"""
    import lightgbm as lgb
    N = len(D["tid"]); C = cellmeans(X, D["G"]); tm = C.mean(1, keepdims=True); i, j = np.triu_indices(15, 1); cf = country_folds(D["country"]); R = {k: np.full((N, 6, 3, 400), np.nan, np.float32) for k in ("season only", "LightGBM bands", "knows the place")}; Y = D["Y"].reshape(N, 6, 3, 400); g = np.random.default_rng(0)
    for t in np.unique(D["tid"]): k = np.flatnonzero(D["tid"] == t); f = np.isfinite(Y[k]); s, n = np.nansum(Y[k], 0), f.sum(0); R["knows the place"][k] = np.where(n - f > 1, (s - np.nan_to_num(Y[k])) / np.maximum(n - f, 1), np.nan)
    good = D["G"].reshape(N, 400) > .3
    for f in range(5):
        te_t = cf == f; tr_t = ~te_t & ~near_test(D["lat"], D["lon"], te_t); tr, te = np.flatnonzero(tr_t[D["tid"]]), np.flatnonzero(te_t[D["tid"]])
        if not len(te) or len(tr) < 4: continue
        a, b = np.nonzero(good[tr]); k = g.permutation(len(a))[:300000]; a, b = tr[a[k]], b[k]; F = lambda q, c: np.concatenate([C[q, c], C[q, c][:, i] - C[q, c][:, j], np.broadcast_to(tm[q, 0], (len(q), 15)), D["aux"][q]], 1); XA = F(a, b); qa, qb = np.repeat(te, 400), np.tile(np.arange(400), len(te)); XB = F(qa, qb)
        for l in range(6):
            for s in range(3):
                y = Y[a, l, s, b]; o = np.isfinite(y)
                if o.sum() < 500: continue
                for nm, P, Q, T in (("LightGBM bands", XA, XB, trees), ("season only", D["aux"][a], D["aux"][qa], 80)): R[nm][te, l, s] = lgb.LGBMRegressor(n_estimators=T, learning_rate=.05, num_leaves=31, min_child_samples=200, colsample_bytree=.4, subsample=.7, subsample_freq=1, verbose=-1, n_jobs=-1).fit(P[o], y[o]).predict(Q).reshape(-1, 400)
        log("references fold", f)
    return {k: v.reshape(N, 6, 3, 20, 20) for k, v in R.items()}

def r2(y, p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

def scores(D, P, regions):
    """R2 over all cells, inside tiles (place against place, tile mean removed) and between tile means; interval by resampling whole tiles"""
    import pandas as pd
    rows = []; N = len(D["tid"]); good = D["G"] > .3
    for rn, rs in regions.items():
        for l, ld in enumerate(LEADS):
            for s, gn in enumerate(GAS):
                y = D["Y"][:, l, s]; ok = np.isfinite(y) & good & rs[D["tid"]][:, None, None]
                for k in P: ok &= np.isfinite(P[k][:, l, s])
                if ok.sum() < 300: continue
                sc = np.broadcast_to(np.arange(N)[:, None, None], y.shape)[ok]; yy = y[ok].astype(float); u, i = np.unique(sc, return_inverse=True); c = np.bincount(i); mn = lambda v: np.bincount(i, v) / c; t = D["tid"][u]; ym = mn(yy); base = None
                for k in P:
                    p = P[k][:, l, s][ok].astype(float); pm = mn(p); e2 = np.bincount(i, (yy - p) ** 2); r = dict(region=rn, lead=ld, gas=gn, model=k, cells=len(yy), R2=r2(yy, p), R2_tile_means=r2(ym, pm) if len(u) > 5 else np.nan, R2_inside=r2(yy - ym[i], p - pm[i]), corr_inside=np.corrcoef(yy - ym[i], p - pm[i])[0, 1] if np.std(p - pm[i]) > 1e-9 else 0.)
                    if k == "SpectralNet": base = e2
                    elif base is not None and len(np.unique(t)) > 4:
                        ut, ti = np.unique(t, return_inverse=True); a, b = np.bincount(ti, e2 - base), np.bincount(ti, np.bincount(i, (yy - yy.mean()) ** 2)); J = np.random.default_rng(0).integers(0, len(ut), (500, len(ut))); v = a[J].sum(1) / b[J].sum(1); r.update(net_gain=a.sum() / b.sum(), gain_lo=np.percentile(v, 2.5), gain_hi=np.percentile(v, 97.5))
                    rows.append(r)
    return pd.DataFrame(rows)

def main(epochs=40, bs=16, smoke=False):
    import multiprocessing as mp, pandas as pd
    out, tmp = "/kaggle/working", "/tmp/spec"; os.makedirs(tmp, exist_ok=True); D = load(tmp); X = np.load(f"{tmp}/X.npy", mmap_mode="r"); import torch; ng = max(torch.cuda.device_count(), 1); N = len(D["tid"]); cf = country_folds(D["country"]); log("fold sizes", np.bincount(cf[D["tid"]], minlength=5), "GPUs", ng)
    q = [(f, k % ng, tmp, epochs, bs, 0) for k, f in enumerate([f for f in range(5) if (cf == f).any()])]
    with mp.get_context("spawn").Pool(ng, maxtasksperchild=1) as pool:                                # folds on the GPUs while the CPU fits the reference models
        rs = [pool.apply_async(train_fold, (j,)) for j in q]; ref = references(D, X, 30 if smoke else 200); [log("finished", r.get()) for r in rs]
    P = {}; ex = {}
    for f in glob.glob(f"{tmp}/pred*.npz"):
        z = np.load(f)
        for k, nm in (("total", "SpectralNet"), ("land", "land branch only (no blue)"), ("wrong day", "wrong day"), ("wrong day, blue only", "blue bands from wrong day"), ("no 8.6 um", "without 8.6 um")): P.setdefault(nm, np.full((N, 6, 3, 20, 20), np.nan, np.float32))[z["te"]] = z[k]
        ex.setdefault("lv", np.full((N, 6, 3, 20, 20), np.nan, np.float32))[z["te"]] = z["lv"]; ex.setdefault("plant", np.full((N, 20, 20), np.nan, np.float32))[z["te"]] = z["plant"]
    P.update(ref); reg = {"all countries (each unseen)": np.ones(len(D["tile"]), bool), "India (unseen)": D["country"] == "IND", "Tamil Nadu (unseen)": D["kind"] == "TN"}; S = scores(D, P, reg); S.to_csv(f"{out}/spectral_scores.csv", index=False); pd.set_option("display.width", 250)
    for rn in reg:
        q = S[S.region == rn]
        if len(q): print(f"\n=== R2, {rn} ===\n" + q.pivot_table(index=["gas", "model"], columns="lead", values="R2", sort=False).round(3).to_string() + "\n--- inside tiles (place against place) ---\n" + q.pivot_table(index=["gas", "model"], columns="lead", values="R2_inside", sort=False).round(3).to_string(), flush=True)
    print("\n=== gain of SpectralNet over each reference (R2 units, 95 % by tile) ===\n" + S[(S.region == list(reg)[0]) & S.net_gain.notna()].assign(g=lambda q: q.apply(lambda r: f"{r.net_gain:+.3f} [{r.gain_lo:+.3f},{r.gain_hi:+.3f}]", axis=1)).pivot_table(index=["gas", "model"], columns="lead", values="g", aggfunc="first", sort=False).to_string())
    z = np.abs(D["Y"] - P["SpectralNet"]) / np.exp(.5 * np.clip(ex["lv"], -6, 6)); f = np.isfinite(z) & (D["G"] > .3)[:, None, None]; print("\nrange check (should be 0.80 / 0.95):", {g: (round(float((z[:, :, s][f[:, :, s]] < 1.2816).mean()), 3), round(float((z[:, :, s][f[:, :, s]] < 1.96).mean()), 3)) for s, g in enumerate(GAS)})
    # plants: mean over the dates of a tile, in countries never seen
    from sklearn.metrics import roc_auc_score, average_precision_score
    T = np.unique(D["tid"]); avg = lambda V: np.stack([np.nanmean(np.where((D["G"] > .3)[D["tid"] == t], V[D["tid"] == t], np.nan), 0) for t in T]); xs = avg((P["SpectralNet"] - P["land branch only (no blue)"])[:, 0, 0]); L = {"plant output": avg(ex["plant"]), "NO2 excess over land": xs, "NO2 total": avg(P["SpectralNet"][:, 0, 0]), "S5P NO2 (not allowed at use time)": avg(D["Y"][:, 0, 0])}; big = D["P"][T] >= 500; near = np.stack([np.max([np.roll(np.pad(b, 1), (a, c), (0, 1))[1:-1, 1:-1] for a in (-1, 0, 1) for c in (-1, 0, 1)], 0) for b in big]) & ~big; rw = []
    for rn, rr in reg.items():
        for k, v in L.items():
            o = np.isfinite(v) & ~near & rr[T][:, None, None]; y_, v_ = big[o], v[o]
            if y_.sum() > 1: rw.append(dict(region=rn, score=k, plants=int(y_.sum()), cells=len(y_), AUC=roc_auc_score(y_, v_), avg_precision=average_precision_score(y_, v_), chance=float(y_.mean())))
    pd.DataFrame(rw).to_csv(f"{out}/spectral_plants.csv", index=False); print("\n=== finding thermal plants of 500 MW or more ===\n" + pd.DataFrame(rw).round(3).to_string(index=False))
    pv = L["plant output"]; tn = [(D["tile"][t], int(D["P"][t][r, c]), round(float(pv[k][r, c]), 3), int((pv[k] > pv[k][r, c]).sum() + 1)) for k, t in enumerate(T) if D["kind"][t] == "TN" for r, c in zip(*np.nonzero(big[k])) if np.isfinite(pv[k][r, c])]; print("Tamil Nadu plants (tile, MW, probability, rank among 400 cells of the tile):", tn)
    np.savez_compressed(f"{out}/spectral_maps.npz", tile=D["tile"][T], kind=D["kind"][T], country=D["country"][T], plant=pv, no2=L["NO2 total"], s5p=L["S5P NO2 (not allowed at use time)"], excess=xs, mw=D["P"][T])
    import shutil; [shutil.copy(f, out) for f in glob.glob(f"{tmp}/spectral_fold*.pt")]; log("done")

if __name__ == "__main__": main(**({"epochs": 2, "bs": 4, "smoke": True} if SMOKE else {}))
