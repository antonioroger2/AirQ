"""A small made-up world with the same files as the real data: 25 places (test and training) + 8 new ones (training only)."""

import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, f"{HERE}/model", f"{HERE}/collect"]
os.chdir(HERE)
import jobs  # noqa: E402

OLD, NEW, DAYS, FIRST = 25, 8, 3152, np.datetime64("2018-04-30")
COUNTRIES = np.array(["IND", "USA", "CHN", "BRA", "AUS", "FRA", "ZAF"])


def run_script(root, name, text, out):
    """runs a finished job script with the Kaggle folders replaced by local ones"""
    for old, new in (("/kaggle/input", "in"), ("/kaggle/working", out), ("/tmp/airq", "tmp_" + name)):
        text = text.replace(old, str(root / new))
    (root / out).mkdir(exist_ok=True)
    (root / f"{name}.py").write_text(text)
    q = subprocess.run([sys.executable, str(root / f"{name}.py")], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr[-2000:]
    return q.stdout


def side(r, n, k, tag, folder, gas):
    """n places with k images each"""
    t = np.sort(np.stack([r.choice(np.arange(200, DAYS - 200), k, replace=False) for _ in range(n)]), 1).ravel()
    N, place = n * k, np.repeat(np.arange(n), k)
    X = r.integers(500, 9000, (N, 15, 80, 80)).astype(np.uint16)
    X[:, :, :8, :8] = 0  # a cloud
    Y = r.normal(20, 5, (N, 6, 3, 20, 20)).astype(np.float16)
    Y[:, 0] = gas[t, place]
    np.save(folder / f"{tag}1_X.npy", X)
    np.save(folder / f"{tag}1_S.npy", r.integers(1, 900, (N, 15, 20, 20)).astype(np.uint16))
    np.save(folder / f"{tag}1_C.npy", np.full((N, 80, 80), 16, np.uint8))
    np.save(folder / f"{tag}1_Y.npy", Y)
    unsure = np.zeros(N, bool)
    unsure[3] = True
    day = np.array([int(str(FIRST + q).replace("-", "")) for q in t])
    m = dict(noise=np.ones((DAYS, 3)), first_day=str(FIRST), part=np.ones(N, int), row=np.arange(N), place=place)
    m |= dict(day=day, sun=np.full(N, 50.0, np.float32), unsure=unsure, place_kind=np.array(["TN", "x"] * n)[:n])
    m |= dict(place_tile=np.array([f"{tag}{i:03d}" for i in range(n)]), place_country=COUNTRIES[np.arange(n) % 7])
    return m | dict(place_lat=r.uniform(-40, 45, n), place_lon=r.uniform(-170, 170, n))


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    folder, r = root / "in", np.random.default_rng(0)
    folder.mkdir()
    gas = [r.normal(40, 9, (DAYS, n, 3, 20, 20)).astype(np.float16) for n in (OLD, NEW)]
    a, b = side(r, OLD, 8, "P", folder, gas[0]), side(r, NEW, 5, "N", folder, gas[1])
    b["place_lat"][0], b["place_lon"][0] = a["place_lat"][0] + 0.1, a["place_lon"][0]  # 11 km from a test place
    np.savez(folder / "meta.npz", **a)
    np.savez(folder / "meta_new.npz", **b)
    np.save(folder / "daily.npy", gas[0])
    gas[1][0] = np.nan
    read = [str(FIRST + k) for k in range(1, DAYS)]
    block = dict(M=gas[1], C=np.ones(gas[1].shape, np.uint8), first=str(FIRST), tiles=b["place_tile"], days_read=read)
    np.savez(folder / "more_labels_1.npz", **block)
    for name, n in (("fine_old", OLD), ("fine_new", NEW)):
        np.save(folder / f"{name}.npy", r.normal(0, 1, (n, 2, 400, 181)).astype(np.float16))
    np.savez(folder / "fine_days.npz", old=np.full((OLD, 2), 20200101), new=np.full((NEW, 2), 20210101))
    # the three preparation jobs, exactly as they run on Kaggle
    run_script(root, "so2", jobs.script("final-so2"), "in")
    N = len(a["day"])
    np.save(
        folder / "so2_month.npy", r.normal(100, 60, (N, 6, 20, 20)).astype(np.float16)
    )  # filled, for the training tests
    run_script(root, "prepare", jobs.script("final-prepare"), "in")
    run_script(root, "s5", jobs.script("final-s5-inputs"), "in")
    return root, a, b
