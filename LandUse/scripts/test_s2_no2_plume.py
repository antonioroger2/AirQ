import numpy as np, s2_no2_plume as p
def world(tau, haze=0., n=36, seed=0):
    g = np.random.default_rng(seed); wd = g.uniform(0, 360, n); ws = np.full(n, 4.); day = np.arange(n) * 10
    base = g.normal(size=(5, p.NP, p.NP)) * .1 - 2; season = g.normal(size=(p.NP, p.NP)); L = []
    for i in range(n):
        ch = np.array([.5, .6, .8, 1, .9])[:, None, None] * season * .03 * np.sin(i) + g.normal(size=(5, p.NP, p.NP)) * .02
        t = np.radians(wd[i] + 180); al = p.X * np.sin(t) + p.Y * np.cos(t); cr = p.X * np.cos(t) - p.Y * np.sin(t); pl = np.where(al > 0, np.exp(-.5 * (cr / np.maximum(.3 * al, .1)) ** 2), 0)
        L.append(base + ch - np.array([1, .45, .1, .02, 0])[:, None, None] * tau * pl + haze * np.array([1, .9, .8, .7, .3])[:, None, None] * pl)
    L = np.array(L, np.float32); return p.summary(p.retrieve(L, day, wd, ws, np.isfinite(L).all(1)), wd, ws, day)
def test_plume_found():
    T = world(.02)["B1"]; print(T); assert T["lo"] > .5 and T["p_shuffled_wind"] < .05
def test_nothing_found_when_absent():
    T = world(0.)["B1"]; print(T); assert T["lo"] < 0.02 and abs(T["tau_pct"]) < .1
def test_downwind_direction():
    s = p.sector(270.)                      # wind from the west blows to the east
    assert p.X[s].mean() > 3 and abs(p.Y[s].mean()) < .1 and p.Y[p.sector(180.)].mean() > 3
