"""synthetic checks for landuse_v41 (no data, no lightgbm needed): planted land-use signal is found, shuffled is not, no look-ahead."""
import types, numpy as np, pandas as pd, landuse_v41 as v

def fake(X, y, seed=0, trees=0, leaves=0, leaf=0, col=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=20, learning_rate=.2, max_leaf_nodes=8, random_state=0, early_stopping=False).fit(X, y)

def world(tmp, future=0.0):
    v.gbm = fake; v.SCALES = (1.0, 10.0); v.DAYS = {5: 1, 30: 6}
    H, W = 24, 24; N = H * W; g = np.random.default_rng(0); dates = pd.DatetimeIndex([pd.Timestamp(y, 1, 1) + pd.Timedelta(days=5 * i) for y in range(2019, 2027) for i in range(73)])
    T = len(dates); lu = g.normal(size=N); doy = dates.dayofyear.values
    st = np.zeros(T)
    for t in range(1, T): st[t] = .8 * st[t - 1] + g.normal() * .1
    Y = (.4 * lu[None] + .2 * np.cos(2 * np.pi * doy / 365)[:, None] * (1 + .5 * lu)[None] + st[:, None] + g.normal(size=(T, N)) * .4).astype(np.float32)
    Y[g.random((T, N)) < .2] = np.nan
    land = np.zeros((T, N)); land[:] = g.normal(size=(T, N))                          # land-surface departure that drives NO2 one window later
    for t in range(1, T): land[t] = .95 * land[t - 1] + .3 * land[t]
    Y[1:] += (.25 * land[:-1]).astype(np.float32); S2 = (np.cos(2 * np.pi * doy / 365)[:, None] + land + g.normal(size=(T, N)) * .1).astype(np.float32)[:, None]
    if future: S2[dates.year.values == 2026] += future
    if future: Y[dates.year.values == 2026] += future
    r, c = np.divmod(np.arange(N), W); fold = ((r // 8) * 3 + c // 8) % 5; a = types.SimpleNamespace(out=str(tmp), first=2021, dev=2023, final=2025, rows=10000, trees=0, reps=100, growth_names=("gr",))
    X = np.column_stack([lu, g.normal(size=N)]); reg = np.where(c < 12, "Tamil Nadu", "Karnataka")
    return v.run(Y, dates, np.arange(N), (H, W), fold, {f: fold == f for f in range(5)}, lambda y: X, np.column_stack([r, c]).astype(float),
                 lambda y: {"built": lu, "gr": X[:, 1]}, X[:, 1:], Y * 0 + g.normal(size=(T, N)).astype(np.float32), Y * 0 + 1, reg, a, S2, ['NDVI'])

def test_land_use_signal(tmp_path):
    sk, gp, cs, latest = world(tmp_path); f = gp[(gp.period == "final 2025-26") & (gp.region == "all") & (gp.scale == "5 km")]
    q = lambda m, r: f[(f.model == m) & (f.minus == r)].mse_cut_pct
    print(pd.read_csv(tmp_path / 'state_layer_weights.csv').query("model=='FULL'").round(2).to_string()); print(f.round(2).to_string()); print(cs.round(4).to_string())
    assert (q("EB_LU", "EB_LUshuf") > 0).all()
    g = f[(f.model == "FULL") & (f.minus == "damped")].set_index(["days", "target"]).mse_cut_pct
    assert g[(5, "window")] > 5 and g[(30, "mean")] > 5
    assert g[(30, "window")] > -2                       # planted signal explains only ~1 % of a single map 30 days out: must do no harm
    h = f[(f.minus == 'FULL') & (f.days == 5)].set_index('model').mse_cut_pct; assert h['S2_now'] > 1 and h['S2_now'] > h['S2_shuf'] + 1    # planted surface signal found, last year's is not
    iv = pd.read_csv(tmp_path / 'intervals.csv'); assert iv.cover80.between(.68, .92).all() and iv.cover95.between(.88, .99).all()
    ce = pd.read_csv(tmp_path / 'ceiling_R2.csv'); assert (ce.km25_known >= ce.model).all(); print(iv.round(2).to_string()); print(ce.round(3).to_string())
    c = cs[cs.own_history == "none"].set_index("model").mse; assert c.EB_LU < c.EB_state * .8 and c.EB_LUshuf > c.EB_state * .95
    assert np.isfinite(latest[(30, "mean")]["FULL"][0]).all() and np.isfinite(sk.R2).all()

def dev_r2(args):
    s = world(*args)[0]; return s[s.period == "dev 2023-24"].R2.values

def test_no_look_ahead(tmp_path):
    """shifting all 2026 values must leave every 2023-24 score unchanged"""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex: a, b = ex.map(dev_r2, [(tmp_path / "a", 0.0), (tmp_path / "b", 3.0)])
    assert len(a) and np.allclose(a, b)
