"""the real job scripts, end to end, on the made-up world"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from conftest import run_script

import jobs

LGBM = """import numpy as np
class LGBMRegressor:
    def __init__(s, **k): pass
    def fit(s, X, y): s.m, s.n = float(np.mean(y)), X.shape[1]; return s
    def predict(s, X): assert X.shape[1] == s.n; return np.full(len(X), s.m)
"""


NETWORKS = {
    "m1_base_0": 'model_jobs("m1")',
    "m1_base_all": 'model_jobs("m1")',
    "m2_base_0": 'model_jobs("m2", s5=True)',
    "country_base_0": "country_jobs()",
    "s2only_small_0": "country_jobs()",
}


def one_network(root, tag, call):
    code = jobs.script("final-model1")
    code = code[: code.rindex("if __name__")] + (
        f'if __name__ == "__main__":\n    J = [j for j in {call} if j["name"] == "{tag}"]\n'
        "    run([dict(J[0], epochs=1, batch=8, few=16, width=(8, 16, 32))], 0.5)\n"
    )
    return run_script(root, tag, code, "out_" + tag)


def test_networks_train(world):
    root = world[0]
    with ThreadPoolExecutor(5) as ex:
        logs = dict(zip(NETWORKS, ex.map(lambda q: one_network(root, *q), NETWORKS.items())))
    for tag, out in logs.items():
        assert "ALL DONE" in out and (root / f"out_{tag}" / f"world_{tag}.pt").exists()
        if tag.endswith("all"):
            assert "TEST" not in out  # trained on every place: no test score is possible
            continue
        p = np.load(root / f"out_{tag}" / f"pred_{tag}.npz")
        assert np.isfinite(p["total"]).all() and ("no_S5P" in p.files) == tag.startswith("m2")


def test_simple_model(world):
    root = world[0]
    (root / "lightgbm.py").write_text(LGBM)
    assert "SIMPLE MODEL DONE" in run_script(root, "simple", jobs.script("final-simple"), "out_simple")
    s = np.load(root / "out_simple" / "simple.npz")
    assert s["place"].max() == 24 and np.isfinite(s["pred"]).any(0).all()


def test_scores(world, tmp_path):
    """predictions of known quality must get the known score, in both models"""
    root, a, _ = world
    g, folder, place = np.random.default_rng(0), tmp_path / "in", a["place"]
    folder.mkdir()
    N, n = len(place), 25
    row, cell = np.repeat(np.arange(N), 20), np.tile(np.arange(20), N)
    truth = g.normal(0, 1, (N, 6, 3, 20, 20)).astype(np.float32)
    s5, tom = np.zeros((N, 9, 20, 20), np.float32), truth[:, 1:3, 1] * 150
    y = truth.reshape(N, 18, 400)[row, :, cell]
    np.savez(folder / "simple.npz", row=row, cell=cell, place=place[row], y=y, pred=y)
    for f, v in (("s5_today", s5), ("so2_tomorrow", tom)):
        np.save(folder / f"{f}.npy", v)
    np.savez(folder / "meta.npz", **a)
    good, bad = truth + g.normal(0, 0.5, truth.shape), np.zeros_like(truth)
    extra = {k: bad[:, [0, 3]] for k in ("no_past_images", "other_place", "other_date", "blue_other_date", "no_S5P")}
    for tag in ("m1_base", "m1_small", "country_base", "country_small", "s2only_small", "m2_base", "m2_small"):
        for f in range(5):
            i = np.flatnonzero(place % 5 == f)
            part = {k: v[i].astype(np.float16) for k, v in dict(extra, total=good, land=good).items()}
            np.savez(folder / f"pred_{tag}_{f}.npz", rows=i, **part)
    out = run_script(tmp_path, "score", jobs.script("final-score"), "out")
    first = lambda text: [float(q) for q in next(l for l in out.splitlines() if l.startswith(text))[62:].split()]
    assert np.allclose(first("NO2 MODEL 1, networks alone"), 0.75, atol=0.03)  # error 0.5 squared = 0.25
    assert np.allclose(first("NO2 MODEL 1 (networks + simple"), 0.9375, atol=0.02)  # half of that error
    assert "SCORES DONE" in out and "MODEL 2 (reads S5P)" in out
