import numpy as np, s2_no2_plume2 as p
def world(Q, haze, n=36, seed=0):
    g = np.random.default_rng(seed); wd = g.uniform(0, 360, n); ws = np.full(n, 4.); day = np.arange(n) * 12; R0 = np.array([.12, .10, .09, .09, .25, .22, .15]); sh = (p.NP, p.NP)
    base = np.log(R0)[:, None, None] + g.normal(size=(7, *sh)) * .08; crop = g.normal(size=sh); L = []
    for i in range(n):
        pl = p.plume(wd[i], 4., 1000.); pl = pl / pl.max(); wide = p.plume(wd[i], 4., Q)
        x = base + np.array([.3, .35, .5, .7, .8, 1, .9])[:, None, None] * crop * .06 * np.sin(day[i] / 58) + g.normal(size=(7, *sh)) * .02
        x[:4] += -p.NO2[:, None, None] * wide + haze * ((p.LAM / 560) ** -1.25 / R0[:4])[:, None, None] * p.plume(wd[i], 4., 3000.); L.append(x)
    C, S, _, _ = p.contrasts(np.array(L, np.float32), day, wd, ws, shuffles=15); r = p.estimate(C, S, R0[:4], nb=200); r["truth"] = 100 * np.mean([p.plume(w, 4., Q)[p.sector(w)].mean() - p.plume(w, 4., Q)[p.sector(w, 90)].mean() for w in wd]); print({k: round(float(v), 3) for k, v in r.items()}); return r
def test_no2_hidden_by_haze():
    r = world(3000., .1); assert r["dB1"] > 0 and r["lo"] > 0 and .6 < r["tau"] / r["truth"] < 1.4 and r["haze"] > 0      # looks BRIGHTER in B1, NO2 still found
def test_haze_only_gives_no_no2():
    r = world(0., .1); assert abs(r["tau"]) < .25 and r["haze"] > 0
def test_nothing():
    r = world(0., 0.); assert abs(r["tau"]) < .2
