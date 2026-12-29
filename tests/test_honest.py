"""no leaks: nothing from the future, no test place near a training place"""

import warnings

import numpy as np

import common
from prepare import history
from s5_inputs import s5_maps, tomorrow
from so2 import month


def test_past_images_are_strictly_older():
    d = np.datetime64("2021-01-01") + 30 * np.arange(8)
    L = np.random.default_rng(0).normal(size=(8, 2, 20, 20)).astype(np.float32)
    use = np.ones(8, bool)
    use[1] = False
    med, _, n = history(L, d, use)
    assert n.tolist() == [0, 1, 1, 2, 3, 4, 5, 6] and np.isnan(med[:4]).all()
    assert np.allclose(med[5], np.median(L[[0, 2, 3, 4]], 0))
    changed = L.copy()
    changed[5:] = 99  # this image and all later ones
    assert np.array_equal(history(changed, d, use)[0][5], med[5])


def test_model2_sees_today_and_answers_start_tomorrow():
    g = np.random.default_rng(0)
    X, t = g.normal(30, 9, (500, 3, 400)), np.array([200])
    later, sooner = X.copy(), X.copy()
    later[201:], sooner[:201] = 999, 999
    assert np.array_equal(s5_maps(X, t), s5_maps(later, t)), "an input changed with a later day"
    assert np.array_equal(tomorrow(X[:, 1], t), tomorrow(sooner[:, 1], t)), "an answer contains today or earlier"


def test_so2_months_start_on_the_image_day():
    warnings.simplefilter("ignore")
    X = np.arange(300.0)[:, None].astype(np.float32)
    o = month(X, np.array([100]))
    X[:100] = 1e6
    assert np.allclose(month(X, np.array([100])), o)


def test_held_out_places_are_the_documented_ones():
    common.random_groups(499)  # stops by itself if the draw is not the documented one


def test_splits(world):
    root, a, b = world
    common.TMP, before = str(root / "in"), common.TMP
    z = common.load_meta()
    common.TMP = before
    D, c = common.distance_km(z["place_lat"], z["place_lon"]), z["place_country"].astype(str)
    for kind, km in (("random", 150), ("country", 250)):
        seen = []
        for fold in range(5):
            tr, te = common.split(z, kind, fold)
            assert te.max() < 25 and D[np.ix_(tr, te)].min() > km
            assert not (0 in te and 25 in tr), "a new place 11 km from a test place must not be trained on"
            assert kind == "random" or not set(c[tr]) & set(c[te])
            seen += te.tolist()
        assert sorted(seen) == list(range(25)), "every place is tested exactly once"
