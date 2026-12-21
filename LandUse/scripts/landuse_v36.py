#!/usr/bin/env python3
"""landuse_v36.py - Kaggle version 36: point-source (thermal power plant) exposure as network inputs.

Version 35 (7-year 2019-2025 trend target): the land-use growth signal is strong in Karnataka/Kerala/Andhra (r 0.32) but
absent within Tamil Nadu (r -0.01), where large thermal plants (Neyveli, Mettur, Thoothukudi, Ennore/North Chennai) drive
much of the NO2 change and their plumes reach beyond the 30 km mask. Land cover cannot see a power station, so the
network must explain plant-driven change with whatever land cover happens to be near it. Version 36 adds an emission-
inventory input: per-year plant exposure log1p(sum capacity * exp(-d/s)), s = 10/25/50 km, counting each plant from its
commissioning year (WRI Global Power Plant Database; unknown year = present throughout). Not weather, not NO2.
Designs (7-year target as v35, change weight 3): B_trend3_pm (v35, no plants) vs BP_trend3_pm (+ plant channels), each
with a matched NULL (land-cover changes swapped; plant channels real). Question: does Tamil Nadu's land-use growth
signal appear once point sources are accounted for, and does the plant-aware model transfer both ways?

landuse_v35.py - Kaggle version 35: the growth network trained on the FULL 2019-2025 NO2 record (7-year trend target).

Version 34 found that local NO2 trends strongly mean-revert (2019-23 trend vs 2024-25 change: r -0.46) and that the
network trained on 2019-2023 trends partly learned those transients (its 2024-25 forecast r -0.11, partial r given
persistence ~0). Version 35 makes the change target robust: the trend term fits each cell's local NO2 trend over all
seven years 2019-2025 (land cover 2019-2023 as input; predicted trend over the land-cover years, same units %/yr),
and the level term the 2019-2025 mean. Transients that reverse within the record then cancel instead of being learned.
Everything else as version 33 (gap cells kept, plant zones and land-cover conflicts out of the change loss, matched
NULLs, 2 block grids x 5 folds x 8 members, transfer both ways, final ensemble + projection). Scored against the
2019-2025 local trend; compare with the v23/v25 regression effect over 2019-25 (0.34, CI 0.20-0.44).

landuse_v33.py - Kaggle version 33: fill the map gaps (cells without a complete Sentinel-2 composite).

The blank patches in the version 29-31 maps (coast east of Neyveli to Puducherry, west of Hosur, Palakkad) are not missing
NO2 or land cover: one seasonal Sentinel-2 composite (season 0, also in 2023) has almost no clear pixels there (11-14 % of
those cells vs 94-100 % in the other season), and the cell filter required every composite to be complete. io-lulc land
cover is complete there. Version 33 = version 31 with --s2_optional: such cells are kept, their Sentinel-2 features are 0
and the existing coverage channel (0) tells the network Sentinel-2 is absent, so it relies on land cover there. Land-cover
inputs are standardised over all land-cover cells. Scored on all cells and separately on the newly added cells.

landuse_v31.py - Kaggle version 31: version 28 re-run with land-cover conflict cells out of the change loss.

Version 30 cross-checked io-lulc against ESA WorldCover 2021 on the 5 km grid: built-up levels agree well in Tamil Nadu,
Karnataka and Andhra (r 0.84-0.95; io-lulc counts whole settlements, so it reads ~3x higher), but 524 cells (5.4 %)
have far less WorldCover built-up than their io-lulc level predicts (> 2 SD below a log-log calibration). They are
mostly forest in WorldCover (75 % trees; the Western Ghats patch on the Tamil Nadu-Kerala border is one), and io-lulc
shows them "growing" twice as fast as other cells (3.7 vs 1.9 pp 2019-23): a classification artefact, not growth.
The mask is defined from the two land-cover products only (never from NO2). Version 31 = version 28 exactly (same
designs, seeds, folds, transfer), with those cells also removed from the change loss and from the Tamil Nadu transfer
masks; scored on all cells and on cells beyond plant zones and conflicts. The notebook then re-trains the final
ensemble (landuse_v29.py --lc_conflict) and projects with the conflict cells' growth switched off.

landuse_v28.py - Kaggle version 28: is the version 27 transfer result robust?

Version 27: B_trend_pm (trend target, power-plant zones out of the change loss) transferred Tamil Nadu -> neighbours
with r 0.191 (95 % CI 0.03-0.32) vs its NULL 0.022 - the first successful transfer. Version 28 checks it:
  - paired block-bootstrap transfer gap vs the matched NULL
  - the reverse direction: neighbours (Karnataka/Kerala/Andhra) -> Tamil Nadu beyond plant zones
  - 16 members per transfer model (2 seed sets), 8 per fold in cross-validation, 2 block grids
  - trend weight 3 as well as 10 (does a lower weight keep the static map without losing growth?)
Nothing else changes (data, loss, scoring as version 27).

landuse_v27.py - Kaggle version 27: the growth-learning network without power-plant contamination, plus a trend target.

Version 26 result: matched gaps vs NULL are solid (B_l10 +0.079, 95 % CI 0.04-0.12; B_l3 +0.072), the monotone prior
changes nothing (-0.002), but Tamil Nadu -> neighbours transfer still fails (B_l3 0.055 vs NULL 0.068). Version 25
showed why Tamil Nadu is the hard part: cells within 30 km of thermal plants >= 500 MW (5.5 % of Tamil Nadu, none in
the neighbours) have a local NO2 trend of +0.73 %/yr against -0.03 elsewhere, driven by plant output that land cover
cannot see. In the change loss those cells teach the network noise. Version 27:
  - "_pm" designs: plant zones are removed from the CHANGE loss (kept in the level loss); the zone is fixed in advance
    from the WRI Global Power Plant Database (thermal, >= 500 MW, 30 km) - not tuned on results
  - "trend" designs: the change term fits the per-cell OLS trend of local log NO2 (the scored quantity) instead of
    the yearly deviations (less year-to-year classification and retrieval noise)
  - every design has a matched NULL (land-cover changes swapped between cells), same loss, same mask
  - scored on all cells and on cells beyond the plant zones; transfer Tamil Nadu (beyond plants) -> neighbours
  - the lr-scheduler warning (GradScaler skips the first steps) is silenced; behaviour unchanged

Version 26 description follows.
landuse_v26.py - Kaggle version 26: the growth-learning network, refined and tested fairly.

Version 24 result: a network trained on land-use change learns growth (B_change_l3 out-of-fold local-trend r 0.140,
95 % CI 0.08-0.20; beats the space-for-time network by 0.16 and the NULL by 0.08). But its NULL was trained with
lambda 1, not 3. Version 26:
  - matched NULLs: every design has a NULL with the SAME loss weight, trained on land-cover changes swapped between cells
  - lambda 3 and 10; an optional soft monotone prior (emission must not fall when built area rises: penalty on
    negative d emission / d built, a standard land-use-regression assumption) as a separate, clearly labelled design
  - 8 members per fold and 2 spatial block grids (different offsets), predictions averaged -> less variance
  - transfer Tamil Nadu -> neighbours for the best design and its NULL
Everything else as version 24 (same data, loss, scoring, logs).

Version 24 description follows.
landuse_v24.py - an emission-dispersion network that LEARNS GROWTH (trained on land-use change).

Versions 21-23: networks trained on the multi-year MEAN NO2 map (space-for-time) learned the static map and passed on
little of the growth signal; the growth effect was found only by a transparent regression (v23: +0.34-0.45 %/yr local
NO2 per pp/yr of built-area growth within 16 km, robust to controls and placebos, reach 5-16 km).

Version 24 trains the network on the panel of years directly. One shared network maps the land cover of year y to the NO2
of year y: pred_y = EDN(LC_y [, static Sentinel-2]). The loss has two parts, each normalised by its target variance:
  level  : mean over years of pred_y   vs  multi-year mean log NO2               (where NO2 is high)
  change : within-cell yearly deviations of LOCAL pred_y vs of LOCAL observed NO2 (how NO2 moves when land cover moves)
LOCAL = minus the ~104 km masked box mean, the same operator for prediction and observation; it removes each year's
weather, COVID and processor changes. Within-cell deviations remove everything static, so the change term can only be
fitted through land-cover change: the network must learn growth. Inputs: land cover per year (7 classes) [+ 66
time-invariant Sentinel-2 features]. No NO2 history, weather, coordinates or calendar as input.

Models (out-of-fold, 5 x 44 km spatial blocks with 2-cell buffer, 3 members each):
  A_change      land cover only, level + change loss (lambda 1)
  B_change      land cover + Sentinel-2, level + change loss (lambda 1)
  B_change_l3   same, lambda 3
  B_level       land cover + Sentinel-2, level loss only (= the v21 space-for-time network; ablation)
  NULL          B_change trained on land-cover changes swapped between cells (learns no real growth); scored on real inputs
Scores: local NO2 trend 2019-2023 observed vs predicted (Pearson, Spearman, partial r given NO2 level, 44 km block
bootstrap CI), paired bootstrap gaps vs NULL and vs B_level, within-cell year-to-year r, model-implied growth effect
(predicted trend regressed on built-area trend within 16 km; observed v23 value 0.45), map R2 of the mean,
transfer Tamil Nadu -> Karnataka/Kerala/Andhra (20 km gap). Projection to the horizon with the best change model.
Every network's training is logged (epochs run, best epoch, train / validation losses) to training_log.csv.
Speed: one process per GPU x 2 (T4 x2), mixed precision for the emission MLP (fp16), dispersion convolution in fp32;
on CPU 4 processes x 1 thread.
"""
import argparse, itertools, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landuse_v12 import s5p_grid, dilate, block_folds, log, boxmean, r2
from landuse_v15 import TOWNS, design_sets
from landuse_v16 import regions_within
from landuse_v18 import build_nets
from landuse_v20 import s5p_year, logmean, chg_metrics
from landuse_v21 import CLASSES, NEIGH, SITES, RINGS, io_years, slope
from landuse_v25 import thermal_plants

LCN = [f"lc_{nm}" for nm in CLASSES.values()]
BI = LCN.index("lc_built")


# ----------------------------------------------------------------------------- panel training
def train_panel(job):
    """job: dict(X (Y,C,H,W) f32, ylev (H,W), yloc (Y,H,W), fit_mask (H,W), evm (H,W), lam, seed, epochs, device, tag)."""
    import torch, torch.nn.functional as F, warnings
    warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()`")
    dev = job["device"]; amp = dev.startswith("cuda"); torch.manual_seed(job["seed"]); rng = np.random.default_rng(job["seed"])
    _, EDN = build_nets()
    X = torch.tensor(job["X"], device=dev); Yn, C, H, W = X.shape
    mask = job["fit_mask"]; yc = float(np.nanmedian(job["ylev"][mask]))
    LEV = torch.tensor(np.nan_to_num(job["ylev"] - yc), dtype=torch.float32, device=dev)
    yl = np.nan_to_num(job["yloc"]); dev_o = yl - yl.mean(0, keepdims=True)
    DEV = torch.tensor(dev_o, dtype=torch.float32, device=dev)
    EVM = torch.tensor(job["evm"].astype(np.float32), device=dev)
    bid = (np.arange(H)[:, None] // 8) * 1000 + np.arange(W)[None, :] // 8
    ub = np.unique(bid[mask]); vb = rng.choice(ub, max(1, int(len(ub) * 0.12)), replace=False)
    val = mask & np.isin(bid, vb); fit = mask & ~dilate(val, 1)
    cm = job["cmask"]; trend = job.get("chg", "dev") == "trend"
    tc = np.arange(Yn, dtype=np.float32) - (Yn - 1) / 2; tc = tc / (tc ** 2).sum()           # slope weights
    slo = (tc[:, None, None] * yl).sum(0) if job.get("slo_ext") is None else np.asarray(job["slo_ext"], np.float32)   # external 7-year trend target
    v_lev = float(np.var((job["ylev"] - yc)[fit]))
    v_chg = float(np.var(slo[fit & cm])) if trend else float(np.var(dev_o[:, fit & cm]))
    SLO = torch.tensor(slo, dtype=torch.float32, device=dev); TC = torch.tensor(tc, device=dev)[:, None, None]
    MF = torch.tensor(fit, device=dev); MV = torch.tensor(val, device=dev); CM = torch.tensor(cm, device=dev)
    ones = torch.ones(1, 1, 19, 19, device=dev)
    net = EDN(C).to(dev)
    with torch.no_grad():
        net.b.fill_(float(np.log(np.expm1(0.5)))); net.amp.fill_(float(np.log(np.expm1(0.12))))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, job["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    mono = float(job.get("mono", 0.0)); bch = int(job.get("built_channel", 4))

    def fwd(x, want_pen=False):
        if want_pen: x = x.detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            E = net.emission(x)
        col = F.conv2d(E.float()[:, None], net.kernel()[None, None], padding=net.half)[:, 0]
        out = torch.log(F.softplus(net.b) + col + 1e-4)                          # (Y, H, W)
        if not want_pen: return out
        g = torch.autograd.grad(E.float().sum(), x, create_graph=True)[0][:, bch]
        return out, (torch.relu(-g) ** 2)

    def losses(p, lev, dv, evm, m, cmk, so):
        sm = lambda g: F.conv2d(g[:, None], ones, padding=9)[:, 0]
        locp = p - sm(p * evm) / sm(evm.expand_as(p)).clamp_min(1e-6)
        l_lev = ((p.mean(0) - lev) ** 2)[m].mean() / v_lev
        mc = m & cmk
        if trend:
            l_chg = (((TC * locp).sum(0) - so) ** 2)[mc].mean() / v_chg
        else:
            dp = locp - locp.mean(0, keepdim=True); l_chg = ((dp - dv) ** 2)[:, mc].mean() / v_chg
        return l_lev, l_chg

    best, state, bad, best_ep, hist = 1e9, None, 0, 0, None
    for ep in range(job["epochs"]):
        net.train(); k = int(rng.integers(4)); fl = bool(rng.integers(2))
        xi, lev, dv, evm, m = torch.rot90(X, k, (2, 3)), torch.rot90(LEV, k, (0, 1)), torch.rot90(DEV, k, (1, 2)), torch.rot90(EVM, k, (0, 1)), torch.rot90(MF, k, (0, 1))
        cmk, so = torch.rot90(CM, k, (0, 1)), torch.rot90(SLO, k, (0, 1))
        if fl:
            xi, lev, dv, evm, m = torch.flip(xi, (3,)), torch.flip(lev, (1,)), torch.flip(dv, (2,)), torch.flip(evm, (1,)), torch.flip(m, (1,))
            cmk, so = torch.flip(cmk, (1,)), torch.flip(so, (1,))
        if mono > 0:
            p_, pen = fwd(xi, True); l1, l2 = losses(p_, lev, dv, evm, m, cmk, so); loss = l1 + job["lam"] * l2 + mono * pen[:, m].mean() / (pen.detach()[:, m].mean() + 1e-3)
        else:
            l1, l2 = losses(fwd(xi), lev, dv, evm, m, cmk, so); loss = l1 + job["lam"] * l2
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad():
                p = fwd(X); v1, v2 = losses(p, LEV, DEV, EVM, MV, CM, SLO); vl = float(v1 + job["lam"] * v2)
                if job["lam"] == 0: vl = float(v1)
            if vl < best - 1e-5:
                best, bad, best_ep = vl, 0, ep; state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
                hist = dict(train_level=float(l1.detach()), train_change=float(l2.detach()), val_level=float(v1), val_change=float(v2))
            else:
                bad += 1
                if bad >= 20: break
    return dict(state={k_: v.cpu() for k_, v in state.items()}, yc=yc, tag=job["tag"], epochs_run=ep + 1, best_epoch=best_ep, **hist)


def _chunk(args):
    jobs, dev, threads = args
    import torch
    torch.set_num_threads(threads)
    out, data = [], {}
    for j in jobs:
        if j["arrays"] not in data: data[j["arrays"]] = dict(np.load(j["arrays"]))      # loaded once per worker
        d = data[j["arrays"]]
        j = {**j, "X": d[j["X"]], "fit_mask": d[j["fit_mask"]], "ylev": d["ylev"], "yloc": d["yloc"], "evm": d["evm"], "cmask": d[j.get("cm", "evm")],
                 "slo_ext": d[j["slo"]] if j.get("slo") else None}
        t = time.time(); r = train_panel({**j, "device": dev}); r["minutes"] = (time.time() - t) / 60; r["device"] = dev; out.append(r)
    return out


def train_all(jobs, a):
    import torch, multiprocessing as mp
    ng = torch.cuda.device_count()
    devs = [f"cuda:{i % ng}" for i in range(ng * a.per_gpu)] if ng else ["cpu"] * a.cpu_workers
    threads = 1 if not ng else 2
    order = list(range(len(jobs))); chunks = [order[i::len(devs)] for i in range(len(devs))]
    with ProcessPoolExecutor(len(devs), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_chunk, [([jobs[i] for i in ch], devs[w], threads) for w, ch in enumerate(chunks)]))
    out = [None] * len(jobs)
    for ch, rr in zip(chunks, res):
        for i, r in zip(ch, rr): out[i] = r
    return out


def predict_panel(results, X):
    import torch
    _, EDN = build_nets(); P = []
    with torch.no_grad():
        for r in results:
            net = EDN(X.shape[1]); net.load_state_dict(r["state"]); net.eval()
            P.append(net(torch.tensor(X)).numpy() + r["yc"])
    return np.stack(P)                                                           # (members, Y, H, W)


# ----------------------------------------------------------------------------- main
def main(a):
    import torch
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    log(f"GPUs {torch.cuda.device_count()} x {a.per_gpu} processes; epochs {a.epochs}; members {a.n_ens}")
    feat = pd.read_parquet(a.features); tf5, H, W = s5p_grid(a.s5p_dir); N = H * W
    rows, cols_ = np.mgrid[:H, :W]
    lon = (tf5.c + (cols_ + 0.5) * tf5.a).reshape(-1); lat = (tf5.f + (rows + 0.5) * tf5.e).reshape(-1)
    s2cells = np.zeros(N, bool); s2cells[np.load(a.land_cells)] = True
    reg = regions_within(lon.reshape(H, W), lat.reshape(H, W))
    years = list(range(2019, 2024)); tt = np.array(years, float)
    lc = io_years(years, tf5, H, W, a, a.out)
    L = {y: lc[y][LCN].values.astype(float) for y in years}; npx = {y: lc[y]["lc_npx"].values for y in years}
    full = np.median(np.concatenate([npx[y][npx[y] > 0] for y in years]))
    has_lc = np.logical_and.reduce([npx[y] > 0.5 * full for y in years])
    nyears = years + a.extra_years
    st = {y: s5p_year(a.s5p_dir, y, H, W) for y in nyears}; yl, nn = {}, {}
    for y in nyears: yl[y], nn[y] = logmean(st[y])
    fw = feat["s0_frac_water"].values; wfrac = np.where(np.isfinite(fw), fw, np.mean([L[y][:, LCN.index("lc_water")] for y in years], 0))
    incl = (s2cells | has_lc) if a.s2_optional else s2cells          # s2_optional: cells without a full Sentinel-2 composite kept (cov channel = 0)
    LCM = (has_lc & (reg != "sea/other")) if a.s2_optional else s2cells
    ev = (incl & has_lc & (reg != "sea/other") & (wfrac < 0.8)
          & np.logical_and.reduce([(nn[y] >= a.min_obs) & np.isfinite(yl[y]) for y in nyears]))
    ev2 = ev.reshape(H, W); idx = np.where(ev)[0]
    def loc(d):
        m = ev & np.isfinite(d); g = np.where(m, d, 0.0).reshape(H, W)
        return np.where(m, (g - boxmean(g, m.reshape(H, W).astype(float), 9)).reshape(-1), np.nan)
    LO = np.stack([loc(yl[y]) for y in years])
    obs = slope(np.stack([loc(yl[y]) for y in nyears]), np.array(nyears, float))          # 7-year local trend = target and score
    slo7 = np.nan_to_num(obs).reshape(H, W).astype(np.float32)
    ybar = np.where(ev, np.mean([yl[y] for y in nyears], 0), np.nan)
    log(f"NO2 years {nyears}; trend target over all of them")
    ylev = ybar.reshape(H, W); yloc = np.nan_to_num(LO).reshape(len(years), H, W)
    log(f"evaluated cells {ev.sum()}")
    pl = thermal_plants(a.plants); pl.to_csv(f"{a.out}/thermal_plants.csv", index=False); big = pl[pl.capacity_mw >= 500]
    Dk = np.hypot((lon[:, None] - big.longitude.values[None]) * 108, (lat[:, None] - big.latitude.values[None]) * 111)
    Dall = np.hypot((lon[:, None] - pl.longitude.values[None]) * 108, (lat[:, None] - pl.latitude.values[None]) * 111)
    cy_ = pl.commissioning_year.fillna(0).values
    PSy = {y: np.column_stack([np.log1p((pl.capacity_mw.values[None] * (np.floor(cy_)[None] <= y) * np.exp(-Dall / s_)).sum(1)) for s_ in (10, 25, 50)])
           for y in years}
    log(f"plant channels: capacity online 2019 {pl.capacity_mw[np.floor(cy_) <= 2019].sum():.0f} MW, 2023 {pl.capacity_mw[np.floor(cy_) <= 2023].sum():.0f} MW")
    plantz = (Dk < a.plant_km).any(1)
    lcc = np.zeros(N, bool)
    if a.lc_conflict: lcc[np.load(a.lc_conflict)] = True; log(f"land-cover conflict cells (io-lulc vs WorldCover) out of the change loss: {int((ev & lcc).sum())}")
    clean = ev & ~plantz & ~lcc; cm2 = clean.reshape(H, W)
    log(f"thermal plants {len(pl)}, >= 500 MW {len(big)}; evaluated cells in plant zones {int((ev & plantz).sum())} "
        f"(Tamil Nadu {int((ev & plantz & (reg == 'Tamil Nadu')).sum())})")
    # inputs
    Lbar = np.mean([L[y] for y in years], 0)
    S2c = [c for c in design_sets(feat)["s2_all"] if not c.startswith(RINGS)]; S = feat[S2c].values.astype(float)
    def zs(X_, ref, msk=None):
        msk = s2cells if msk is None else msk
        mu = np.nanmean(ref[msk], 0); sd = np.nanstd(ref[msk], 0) + 1e-6
        return np.where(msk[:, None], np.nan_to_num((X_ - mu) / sd), 0.0).astype(np.float32)
    rast = lambda Z: Z.T.reshape(Z.shape[1], H, W)
    ZS = rast(zs(S, S)); cov = s2cells.reshape(1, H, W).astype(np.float32)
    ZL = {y: zs(L[y], Lbar, LCM) for y in years}; ZLbar = zs(Lbar, Lbar, LCM)
    perm = np.random.default_rng(11).permutation(idx); ZLn = {}
    for y in years:
        z = ZLbar.copy(); z[idx] = ZLbar[idx] + (ZL[y] - ZLbar)[perm]; ZLn[y] = z
    mkA = lambda Z: np.stack([np.concatenate([rast(Z[y]), cov], 0) for y in years]).astype(np.float32)
    mkB = lambda Z: np.stack([np.concatenate([rast(Z[y]), ZS, cov], 0) for y in years]).astype(np.float32)
    XA, XB, XBn = mkA(ZL), mkB(ZL), mkB(ZLn)
    ZP = {y: rast(zs(PSy[y], PSy[years[-1]], LCM)) for y in years}
    mkBP = lambda Z, py=None: np.stack([np.concatenate([rast(Z[y]), ZP[py or y], ZS, cov], 0) for y in years]).astype(np.float32)
    XBP, XBPn = mkBP(ZL), mkBP(ZLn)
    designs = {"B_trend3_pm": (XB, 3.0), "BP_trend3_pm": (XBP, 3.0), "NULL_B_trend3_pm": (XBn, 3.0), "NULL_BP_trend3_pm": (XBPn, 3.0)}
    MONO = {}
    CMK = {dn: ("clean" if dn.endswith("_pm") else "evm") for dn in designs}; CHG = {dn: ("trend" if "trend" in dn else "dev") for dn in designs}
    score_X = {dn: (XBP if "BP_" in dn else XA if dn.startswith("A") else XB) for dn in designs}                                  # NULLs scored on REAL inputs
    folds = {g: block_folds(ev2, H, W, a.block, 5, g) for g in range(a.grids)}
    trm = {(g, f): ev2 & ~dilate((folds[g] == f) & ev2, 2) for g in range(a.grids) for f in range(5)}
    tn = (reg == "Tamil Nadu").reshape(H, W); nb = np.isin(reg, NEIGH).reshape(H, W)
    trT = ev2 & tn & ~dilate(nb & ev2, 4) & cm2; teT = (ev2 & nb & ~dilate(tn & ev2, 4)).reshape(-1)
    trN = ev2 & nb & ~dilate(tn & ev2, 4); teN = (ev2 & tn & ~dilate(nb & ev2, 4) & cm2).reshape(-1)
    DIRS = {"TN->neighbours": ("trT", teT), "neighbours->TN": ("trN", teN)}
    apath = f"{a.out}/_train_arrays.npz"
    np.savez(apath, XA=XA, XB=XB, XBn=XBn, XBP=XBP, XBPn=XBPn, ylev=ylev, yloc=yloc, slo7=slo7, evm=ev2, clean=cm2, trT=trT, trN=trN, all=ev2, **{f"fold{g}_{f}": trm[(g, f)] for g in range(a.grids) for f in range(5)})
    xkey = {dn: (("XBPn" if "BP_" in dn else "XBn") if dn.startswith("NULL") else "XBP" if "BP_" in dn else "XA" if dn.startswith("A") else "XB") for dn in designs}
    base = dict(arrays=apath, epochs=a.epochs, built_channel=BI, slo="slo7")
    jobs = [dict(base, X=xkey[dn], fit_mask=f"fold{g}_{f}", lam=lam, mono=MONO.get(dn, 0.0), cm=CMK[dn], chg=CHG[dn], seed=100000 * g + 1000 * di + 10 * f + e, tag=(dn, (g, f), e))
            for g in range(a.grids) for di, (dn, (X_, lam)) in enumerate(designs.items()) for f in range(5) for e in range(a.n_ens)]
    # transfer jobs: train Tamil Nadu beyond the plant zones only (20 km away from the neighbours)
    TRF = tuple(designs)
    for di_, (dname, (msk, _)) in enumerate(DIRS.items()):
        for dn in TRF:
            jobs += [dict(base, X=xkey[dn], fit_mask=msk, lam=designs[dn][1], cm=CMK[dn], chg=CHG[dn], seed=9000 + 100 * di_ + e,
                          tag=(f"transfer {dname} {dn}", (-1, -1), e)) for e in range(2 * a.n_ens)]
    jm = next(j for j in jobs if j.get("chg") == "trend")
    t1 = time.time(); sm_ = _chunk(([dict(jobs[0], epochs=10), dict(jm, epochs=10)], "cuda:0" if torch.cuda.is_available() else "cpu", 4))[1]   # fail fast (incl. monotone)
    _d = np.load(apath); assert "slo7" in _d.files and np.allclose(_d["slo7"], slo7), "7-year target missing from training arrays"
    log(f"smoke test ok: 10 epochs in {time.time() - t1:.1f} s; " + str({k: round(v, 3) for k, v in sm_.items() if k.startswith(("train_", "val_"))}))
    log(f"training {len(jobs)} networks")
    res = train_all(jobs, a)
    tl = pd.DataFrame([{k: v for k, v in r.items() if k != "state"} for r in res])
    tl["design"] = [t[0] for t in tl.tag]; tl["grid"] = [t[1][0] for t in tl.tag]; tl["fold"] = [t[1][1] for t in tl.tag]; tl["member"] = [t[2] for t in tl.tag]
    tl = tl.drop(columns="tag")
    tl.to_csv(f"{a.out}/training_log.csv", index=False)
    log(f"networks trained ({(time.time() - t0) / 60:.0f} min); epochs run median {tl.epochs_run.median():.0f} "
        f"(min {tl.epochs_run.min()}, max {tl.epochs_run.max()}); best epoch median {tl.best_epoch.median():.0f}")
    print(tl.groupby("design")[["epochs_run", "best_epoch", "train_level", "train_change", "val_level", "val_change", "minutes"]].median().round(3).to_string())
    # out-of-fold predictions
    P = {dn: np.zeros((len(years), N)) for dn in designs}
    for dn in designs:
        for g in range(a.grids):
            for f in range(5):
                rr = [r for r, j in zip(res, jobs) if j["tag"][0] == dn and j["tag"][1] == (g, f)]
                pf = predict_panel(rr, score_X[dn]).mean(0).reshape(len(years), N); te = (folds[g] == f).reshape(-1) & ev
                P[dn][:, te] += pf[:, te] / a.grids
    for dn in designs: P[dn][:, ~ev] = np.nan
    ptr = {dn: slope(np.stack([loc(P[dn][i]) for i in range(len(years))]), tt) for dn in designs}
    pdev = {dn: np.stack([loc(P[dn][i]) for i in range(len(years))]) for dn in designs}
    # metrics
    bid = ((np.arange(N) // W) // a.block) * 1000 + (np.arange(N) % W) // a.block
    rngb = np.random.default_rng(5)
    grp = [np.where(bid[ev] == u)[0] for u in np.unique(bid[ev])]
    BOOT = [np.concatenate([grp[k] for k in rngb.integers(0, len(grp), len(grp))]) for _ in range(a.reps)]
    cr = lambda o, p: np.corrcoef(o, p)[0, 1]
    o_ev = obs[ev]; rg = reg[ev]
    b16 = boxmean(np.where(ev, slope(np.stack([L[y][:, BI] for y in years]), tt), 0).reshape(H, W), ev2.astype(float), 1).reshape(-1)
    x16 = loc(b16)[ev] * 100
    rows_ = []
    for dn in designs:
        p_ev = ptr[dn][ev]
        for scope, sm in {"all": np.ones(len(idx), bool), "Tamil Nadu": rg == "Tamil Nadu", "Karnataka+Kerala+Andhra": np.isin(rg, NEIGH),
                          "all beyond plants": ~plantz[ev], "Tamil Nadu beyond plants": (rg == "Tamil Nadu") & ~plantz[ev],
                          "all beyond plants & LC conflicts": ~plantz[ev] & ~lcc[ev], "cells without full Sentinel-2 (new)": ~s2cells[ev]}.items():
            pos = -np.ones(len(idx), int); sub = np.where(sm)[0]; pos[sub] = np.arange(len(sub))
            bs = [cr(o_ev[sub][pos[ii][pos[ii] >= 0]], p_ev[sub][pos[ii][pos[ii] >= 0]]) for ii in BOOT]
            rows_.append(dict(model=dn, scope=scope, **chg_metrics(o_ev[sub], p_ev[sub], ybar[ev][sub], True),
                              r_CI95_lo=np.nanpercentile(bs, 2.5), r_CI95_hi=np.nanpercentile(bs, 97.5)))
        within = cr((LO - LO.mean(0))[:, ev].ravel(), (pdev[dn] - pdev[dn].mean(0))[:, ev].ravel())
        implied = np.polyfit(x16, p_ev * 100, 1)[0]
        rows_[-7].update(within_cell_r=within, implied_growth_effect=implied, map_R2=r2(ybar[ev], P[dn].mean(0)[ev]))
    hind = pd.DataFrame(rows_)
    gaps = []
    clean_ev = ~plantz[ev]; clean2_ev = ~plantz[ev] & ~lcc[ev]
    for (dn, ref), scope in itertools.product((("B_trend3_pm", "NULL_B_trend3_pm"), ("BP_trend3_pm", "NULL_BP_trend3_pm"), ("BP_trend3_pm", "B_trend3_pm")),
                                              ("all", "beyond plants", "beyond plants & LC conflicts")):
        if True:
            k_ = np.ones(len(idx), bool) if scope == "all" else clean_ev if scope == "beyond plants" else clean2_ev
            g = np.array([cr(o_ev[ii[k_[ii]]], ptr[dn][ev][ii[k_[ii]]]) - cr(o_ev[ii[k_[ii]]], ptr[ref][ev][ii[k_[ii]]]) for ii in BOOT])
            gaps.append(dict(model=dn, minus=ref, scope=scope, gap=cr(o_ev[k_], ptr[dn][ev][k_]) - cr(o_ev[k_], ptr[ref][ev][k_]),
                             CI95_lo=np.percentile(g, 2.5), CI95_hi=np.percentile(g, 97.5), p_le_0=float((g <= 0).mean())))
    gaps = pd.DataFrame(gaps)
    obs_eff = np.polyfit(x16, o_ev * 100, 1)[0]
    # transfer (block bootstrap over the neighbour test cells)
    trn, tgap = [], []
    for dname, (_, tem) in DIRS.items():
        tmi = np.where(tem & np.isfinite(obs))[0]; tgrp = [np.where(bid[tmi] == u)[0] for u in np.unique(bid[tmi])]
        TBOOT = [np.concatenate([tgrp[k] for k in rngb.integers(0, len(tgrp), len(tgrp))]) for _ in range(a.reps)]
        PT = {}
        for dn in TRF:
            rr = [r for r, j in zip(res, jobs) if j["tag"][0] == f"transfer {dname} {dn}"]
            for half, sub in (("seeds A", rr[:a.n_ens]), ("seeds B", rr[a.n_ens:]), ("all", rr)):
                pp = predict_panel(sub, score_X[dn]).mean(0).reshape(len(years), N)
                pt = slope(np.stack([loc(pp[i]) for i in range(len(years))]), tt)[tmi]
                if half == "all": PT[dn] = pt
                bb = [np.corrcoef(obs[tmi][ii], pt[ii])[0, 1] for ii in TBOOT]
                trn.append(dict(direction=dname, model=dn, members=half, n_test=len(tmi), **chg_metrics(obs[tmi], pt, ybar[tmi], True),
                                r_CI95_lo=np.percentile(bb, 2.5), r_CI95_hi=np.percentile(bb, 97.5)))
        for dn, ref in (("B_trend3_pm", "NULL_B_trend3_pm"), ("BP_trend3_pm", "NULL_BP_trend3_pm"), ("BP_trend3_pm", "B_trend3_pm")):
            o_ = obs[tmi]; g = np.array([cr(o_[ii], PT[dn][ii]) - cr(o_[ii], PT[ref][ii]) for ii in TBOOT])
            tgap.append(dict(direction=dname, model=dn, minus=ref, gap=cr(o_, PT[dn]) - cr(o_, PT[ref]),
                             CI95_lo=np.percentile(g, 2.5), CI95_hi=np.percentile(g, 97.5), p_le_0=float((g <= 0).mean())))
    trn = pd.DataFrame(trn); tgap = pd.DataFrame(tgap)
    # best change model by out-of-fold trend r (all cells) -> projection
    allr = hind[hind.scope == "all"].set_index("model")["pearson"]
    best = max(("B_trend3_pm", "BP_trend3_pm"), key=lambda k: allr[k]); Xbest, lam = designs[best]
    log(f"best change model: {best}; training {a.n_members} members on all cells for the projection")
    fin = train_all([dict(base, X=xkey[best], fit_mask="all", lam=lam, mono=MONO.get(best, 0.0), cm=CMK[best], chg=CHG[best], seed=7000 + e, tag=("final", (-1, -1), e)) for e in range(a.n_members)], a)
    os.makedirs(f"{a.out}/weights", exist_ok=True)
    for i_, r_ in enumerate(fin): torch.save({"state": r_["state"], "yc": r_["yc"], "design": best, "lam": lam}, f"{a.out}/weights/member_{i_:02d}.pt")
    tc = tt - tt.mean(); LS = np.stack([L[y] for y in years])
    Lsl = (tc[:, None, None] * (LS - LS.mean(0))).sum(0) / (tc ** 2).sum()
    resd = LS - (LS.mean(0) + tc[:, None, None] * Lsl)
    bse = np.sqrt((resd[:, :, BI] ** 2).sum(0) / (len(years) - 2) / (tc ** 2).sum())
    grow = ev & (Lsl[:, BI] > a.grow_thr) & (Lsl[:, BI] / np.maximum(bse, 1e-9) > 2)
    def at(yr):
        X_ = np.clip(LS.mean(0) + (yr - tt.mean()) * Lsl, 0, None); return X_ / np.maximum(X_.sum(1, keepdims=True), 1e-9)
    Lnow = at(2023); Lh = np.where(grow[:, None], at(a.horizon), Lnow)
    mk = (lambda Z: mkBP(Z, years[-1])) if best.startswith("BP") else mkA if best.startswith("A") else mkB
    Xnow = mk({y: zs(Lnow, Lbar, LCM) for y in years})[:1]; Xh = mk({y: zs(Lh, Lbar, LCM) for y in years})[:1]
    pn = predict_panel(fin, Xnow)[:, 0].reshape(len(fin), N); ph = predict_panel(fin, Xh)[:, 0].reshape(len(fin), N)
    pc = 100 * (np.exp(ph - pn) - 1); pcm = pc.mean(0); pcsd = pc.std(0)
    proj = pd.DataFrame([dict(region=g, cells=int(m.sum()), growth_cells=int((m & grow).sum()), mean_pct=float(pcm[m].mean()),
                              mean_pct_growth=float(pcm[m & grow].mean()) if (m & grow).any() else np.nan, p95_pct=float(np.percentile(pcm[m], 95)))
                         for g, m in {"Tamil Nadu": ev & (reg == "Tamil Nadu"), **{r_: ev & (reg == r_) for r_ in NEIGH}}.items() if m.any()])
    sites = []
    for nm, (cx, cy) in {**SITES, **{t_: v for t_, v in TOWNS.items() if t_ not in SITES}}.items():
        d = np.hypot((lon - cx) * 108, (lat - cy) * 111); m = ev & (d < 15)
        if m.sum(): sites.append(dict(site=nm, cells=int(m.sum()), growth_cells=int((m & grow).sum()), built_pp_per_yr=float(Lsl[m, BI].mean() * 100),
                                      pct_to_horizon=float(pcm[m].mean()), member_sd=float(pcsd[m].mean())))
    sites = pd.DataFrame(sites).sort_values("pct_to_horizon", ascending=False)
    # learned kernel reach of the final model
    _, EDN = build_nets(); kr = []
    for r in fin:
        net = EDN(Xbest.shape[1]); net.load_state_dict(r["state"]); k = net.kernel().detach().numpy()
        h = k.shape[0] // 2; yy, xx = np.mgrid[-h:h + 1, -h:h + 1]; rr_ = np.hypot(yy, xx).ravel() * 5.0; w = k.ravel() / k.sum()
        o = np.argsort(rr_); cw = np.cumsum(w[o]); kr.append((rr_[o][np.searchsorted(cw, 0.5)], rr_[o][np.searchsorted(cw, 0.9)]))
    # outputs
    for nm, df in (("trend_hindcast", hind), ("gaps", gaps), ("transfer", trn), ("transfer_gaps", tgap), ("projection_regions", proj), ("projection_sites", sites)):
        df.to_csv(f"{a.out}/{nm}.csv", index=False)
    np.save(f"{a.out}/projection_pct_grid.npy", pcm.reshape(H, W))
    pd.DataFrame({"cell": idx, "region": rg, "lon": lon[ev], "lat": lat[ev], "obs_trend": o_ev, "plant_zone": plantz[ev], "lc_conflict": lcc[ev], **{f"pred_{dn}": ptr[dn][ev] for dn in designs},
                  "pct_to_horizon": pcm[ev]}).to_parquet(f"{a.out}/cells.parquet")
    json.dump({"args": vars(a), "best": best, "observed_growth_effect": obs_eff, "kernel_r50_r90_km": np.mean(kr, 0).tolist(),
               "minutes": (time.time() - t0) / 60}, open(f"{a.out}/run_args.json", "w"), indent=1, default=str)
    print("\n=== Local NO2 trend 2019-2023, observed vs predicted out-of-fold (44 km blocks) ===")
    print(hind.round(3).to_string(index=False))
    print(f"\nobserved growth effect (v23 style, no controls): {obs_eff:.3f} %/yr per pp/yr built within 16 km; "
          "implied_growth_effect = the same slope computed on each model's predicted trend")
    print("\n=== Paired block-bootstrap gaps in trend r (does the model learn growth beyond NULL / space-for-time?) ===\n" + gaps.round(3).to_string(index=False))
    print("\n=== Transfer between regions (20 km gap; plant zones excluded from Tamil Nadu) ===\n" + trn.round(3).to_string(index=False))
    print("\n=== Paired transfer gaps vs matched NULL ===\n" + tgap.round(3).to_string(index=False))
    print(f"\n=== Projection to {a.horizon} with {best} (growth cells continue their built-area trend) ===")
    print(proj.round(2).to_string(index=False)); print(sites.round(2).to_string(index=False))
    print(f"learned dispersion kernel: 50 % within {np.mean(kr, 0)[0]:.0f} km, 90 % within {np.mean(kr, 0)[1]:.0f} km")
    log("done ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5p_dir", required=True); ap.add_argument("--features", required=True); ap.add_argument("--land_cells", required=True)
    ap.add_argument("--out", default="/kaggle/working/landuse_v36"); ap.add_argument("--grids", type=int, default=2); ap.add_argument("--cache_dir", default="/kaggle/input")
    ap.add_argument("--horizon", type=int, default=2030); ap.add_argument("--min_obs", type=int, default=15)
    ap.add_argument("--block", type=int, default=8); ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--n_ens", type=int, default=8); ap.add_argument("--n_members", type=int, default=8); ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--per_gpu", type=int, default=2); ap.add_argument("--cpu_workers", type=int, default=4)
    ap.add_argument("--io_workers", type=int, default=4); ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--grow_thr", type=float, default=0.005)
    ap.add_argument("--plants", default=""); ap.add_argument("--plant_km", type=float, default=30.0)
    ap.add_argument("--extra_years", type=lambda s: [int(x) for x in s.split(",")], default=[2024, 2025])
    ap.add_argument("--s2_optional", action="store_true", help="keep cells lacking a full Sentinel-2 composite (land cover only there)")
    ap.add_argument("--lc_conflict", default="", help=".npy of cells where io-lulc built-up disagrees with ESA WorldCover (v30)")
    main(ap.parse_args())
