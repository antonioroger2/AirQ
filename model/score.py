"""Step 4 (CPU, about 2 min): all final scores on the 499 never-seen places, always on the same images and cells.
R2 over all places together, each place judged alone, and 95 % ranges from redrawing the places."""

import glob

import numpy as np

from common import GAS, INPUT, LEADS, find

HIDDEN = dict(
    no_past_images="past images hidden",
    other_date="picture of another date",
    blue_other_date="only the blue bands of another date",
    other_place="pictures of ANOTHER PLACE",
)
M1, M2, NETS = "MODEL 1 (networks + simple model)", "MODEL 2 (reads S5P), networks", "MODEL 1, networks alone"
WORLD, CARRY = "MODEL 1 networks, UNSEEN COUNTRIES", "no model: last 30 days of S5P carried forward"


def sums(y, p, place, n):
    """per place: count, sum, sum of squares, squared error"""
    f = np.isfinite(y) & np.isfinite(p)
    c = lambda v: np.bincount(place[f], v[f], n)
    y0, p0 = np.nan_to_num(y).astype(float), np.nan_to_num(p).astype(float)
    return c(np.ones(len(y))), c(y0), c(y0**2), c((y0 - p0) ** 2)


def r2(N, s, s2, e, w=None):
    w = np.ones(len(N)) if w is None else w
    v = w @ s2 - (w @ s) ** 2 / max(w @ N, 1)
    return 1 - (w @ e) / v if v > 0 else np.nan


def gain(y, p, q, place, n, times=400):
    """R2 of p, R2 of q, difference and its 95 % range, on cells that both have"""
    f = np.isfinite(p) & np.isfinite(q)
    a, b = sums(y, np.where(f, p, np.nan), place, n), sums(y, np.where(f, q, np.nan), place, n)
    g, used, G = np.random.default_rng(1), np.flatnonzero(a[0]), []
    for _ in range(times):
        w = np.bincount(g.choice(used, len(used)), minlength=n).astype(float)
        G.append(r2(*a, w) - r2(*b, w))
    return r2(*a), r2(*b), r2(*a) - r2(*b), *np.nanpercentile(G, (2.5, 97.5))


def alone(y, p, place, n):
    """each place judged alone: median R2, share above 0; and R2 of the place averages"""
    N, s, s2, e = sums(y, p, place, n)
    k = N >= 200
    r = 1 - e[k] / np.maximum(s2[k] - s[k] ** 2 / N[k], 1e-9)
    f = np.isfinite(y) & np.isfinite(p)
    a, b = s[k] / N[k], np.bincount(place[f], p[f].astype(float), n)[k] / N[k]
    return np.median(r), (r > 0).mean(), 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()


def networks(tag, row, cell, n_images, sizes=("base", "small")):
    """predictions of the five test groups at the scored cells, averaged over the network sizes"""
    total = {}
    for size in sizes:
        files = sorted(glob.glob(f"{INPUT}/**/pred_{tag}_{size}_[0-4].npz", recursive=True))
        if not files:
            return None
        assert len(files) == 5, files
        one, seen = {}, np.zeros(n_images, int)
        for f in files:
            z = np.load(f)
            pos = np.full(n_images, -1)
            pos[z["rows"]] = np.arange(len(z["rows"]))
            seen[z["rows"]] += 1
            k = np.flatnonzero(pos[row] >= 0)
            for t in set(z.files) - {"rows"}:
                v = z[t]
                o = one.setdefault(t, np.full((len(row), v.shape[1], 3), np.nan, np.float32))
                o[k] = v.reshape(*v.shape[:3], 400)[pos[row[k]], :, :, cell[k]]
        assert seen.max() <= 1, "an image was scored by two groups"
        for t, v in one.items():
            total[t] = total.get(t, 0) + v / len(sizes)
    return total


def table(title, y, P, place, n):
    print(f"\n=== {title} ===\n{'R2, days ahead':62s}" + "".join(f"{q:6d} " for q in LEADS))
    for g, gas in enumerate(GAS):
        for name, v in P.items():
            leads = range(6) if v.shape[1] == 6 else (0, 3)
            r = {q: r2(*sums(y[:, q, g], v[:, i, g], place, n)) for i, q in enumerate(leads)}
            print(
                f"{gas:4s}{name:58s}" + "".join(f"{r[q]:6.3f} " if q in r else "     - " for q in range(6)), flush=True
            )


def report(title, y, P, m, place, main, pairs):
    n, country, kind = len(m["place_tile"]), m["place_country"].astype(str), m["place_kind"].astype(str)
    areas = {"all never-seen places": np.ones(n, bool), "India": country == "IND", "Tamil Nadu": kind == "TN"}
    for name, w in areas.items():
        k = w[place]
        table(f"{title}: {name}", y[k], {a: v[k] for a, v in P.items()}, place[k], n)
    print(f"\n=== {title}: each place judged alone: median R2 | places above 0 | R2 of place averages ===")
    for g, gas in enumerate(GAS):
        for q in (1, 3, 5):
            for a in main:
                v = alone(y[:, q, g], P[a][:, q, g], place, n)
                print(f"{gas:4s}{LEADS[q]:3d} d {a:58s} {v[0]:+.3f} | {v[1]:.0%} | {v[2]:.3f}", flush=True)
    for a, b in pairs:
        print(f"\n=== {title}: {a}  MINUS  {b}, 95 % range ===")
        for g, gas in enumerate(GAS):
            for q in (1, 3, 5):
                x, w, d, lo, hi = gain(y[:, q, g], P[a][:, q, g], P[b][:, q, g], place, n)
                print(
                    f"{gas:4s}{LEADS[q]:3d} d  {x:.3f} against {w:.3f}  {d:+.3f} ({lo:+.3f} to {hi:+.3f})", flush=True
                )


def score():
    m, s = np.load(find("meta.npz")), np.load(find("simple.npz"))
    row, cell, place, y = s["row"], s["cell"], s["place"], s["y"].reshape(-1, 6, 3)
    simple, n_images = s["pred"].reshape(-1, 6, 3), len(m["day"])
    get = lambda tag, **k: networks(tag, row, cell, n_images, **k)
    one, world, no_sun = get("m1"), get("country"), get("s2only", sizes=("small",))
    small = get("m1", sizes=("small",))["total"]
    mix = (one["total"] + simple) / 2
    P = {M1: mix, NETS: one["total"], "simple model alone": simple, "small networks alone": small}
    P["small networks without sun numbers"] = no_sun["total"]
    P["networks, land branch only (no blue)"] = one["land"]
    P.update({f"networks, {t}": one[k] for k, t in HIDDEN.items()})
    P[WORLD] = world["total"]
    P.update({f"unseen countries, {t}": world[k] for k, t in HIDDEN.items()})
    pairs = [(M1, NETS), ("small networks alone", "small networks without sun numbers"), (WORLD, NETS)]
    report("MODEL 1", y, P, m, place, [M1, NETS, WORLD], pairs)

    two = get("m2")
    if two is None:
        print("\nMODEL 2: no predictions attached\nSCORES DONE", flush=True)
        return
    u, back = np.unique(row, return_inverse=True)
    tom = np.asarray(np.load(find("so2_tomorrow.npy"), mmap_mode="r")[u]).reshape(len(u), 2, 400)[back, :, cell]
    s5 = np.asarray(np.load(find("s5_today.npy"), mmap_mode="r")[u][:, 3:6]).reshape(len(u), 3, 400)[back, :, cell]
    y = y.copy()  # Model 2 is judged on its own answers, which start tomorrow
    y[:, 0] = np.nan
    usual = np.nanstd(y[:, 1:3, 1], 0)
    y[:, 1:3, 1] = np.clip(tom.astype(np.float32) / 150, -12, 12)
    assert (np.abs(np.log(np.nanstd(y[:, 1:3, 1], 0) / usual)) < 0.7).all(), "SO2 answers in different units"
    P = {M2: two["total"], M1: mix, NETS: one["total"], CARRY: np.repeat(s5[:, None].astype(np.float32), 6, 1)}
    P["Model 2, S5P hidden"] = two["no_S5P"]
    P.update({f"Model 2, {t}": two[k] for k, t in HIDDEN.items()})
    report("MODEL 2", y, P, m, place, [M2, M1, CARRY], [(M2, M1), (M2, CARRY)])
    print("SCORES DONE", flush=True)
