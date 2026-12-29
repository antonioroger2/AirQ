"""Step 2 (two GPUs): trains the networks. Each GPU takes the next network from the list, with mixed precision.
Every network is tested on places it never saw and saved; an interrupted run continues from its last pass."""

import copy
import glob
import multiprocessing as mp
import os
import queue
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from common import BLUE, GAS, INPUT, LEADS, OUT, copy_to_local, log, part_names, split, to_scale
from data import Data, stats, to_gpu
from network import LARGE, SMALL, WorldNet, loss_fn

EPOCHS, BATCH, RATE, DECAY = 10, 64, 1e-3, 0.05
PER_PLACE = 24  # at most this many images of a place in one pass, so every place counts about the same
HIDE_PAST = 0.3  # share of training images whose past images are hidden


# ---------- the networks of each run ----------
def five(tag, width, **k):
    return [dict(name=f"{tag}_{f}", fold=f, width=width, **k) for f in range(5)]


def model_jobs(tag, **k):
    """5 large + 5 small networks for the test, and one of each size trained on all places (the ones to deploy)"""
    o = []
    for size, width in (("base", LARGE), ("small", SMALL)):
        o += five(f"{tag}_{size}", width, split="random", **k)
        o += [dict(name=f"{tag}_{size}_all", fold=5, width=width, split="all", **k)]
    return o


def country_jobs():
    """Model 1 on whole unseen countries, and small networks without the sun numbers (Sentinel-2 only)"""
    return (
        five("country_base", LARGE, split="country")
        + five("country_small", SMALL, split="country")
        + five("s2only_small", SMALL, split="random", sun=False)
    )


# ---------- one network ----------
def one_pass(place, rows, g):
    """a new draw for every pass: at most PER_PLACE images of a place"""
    o = g.permutation(rows)
    p = place[o]
    s = np.argsort(p, kind="stable")
    q = p[s]
    start = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    rank = np.arange(len(q)) - np.repeat(start, np.diff(np.r_[start, len(q)]))
    return g.permutation(o[s[rank < PER_PLACE]])


def predict(D, net, st, rows, dev, bs=256, tag="total", other=None):
    """tag says which input is replaced or hidden, to measure what the network really uses"""
    T, L = [], []
    net.eval()
    with torch.no_grad():
        for a in range(0, len(rows), bs):
            i = rows[a : a + bs]
            o = D.get(i, "XSC")
            if other is not None:
                q = D.get(other[a : a + bs], "XSC")
                if tag == "blue other date":
                    for k in "XS":
                        o[k] = o[k].copy()
                        o[k][:, BLUE] = q[k][:, BLUE]
                else:
                    for k in ("X", "S", "C") + (("Hm", "Hs", "F") if tag == "other place" else ()):
                        o[k] = q[k]
            if tag == "no S5P":
                o["S5"] = np.zeros_like(o["S5"])
                o["S5"][:, :6] = np.nan
            hide = torch.ones(len(i), dtype=torch.bool, device=dev) if tag == "no past images" else None
            b, _ = to_gpu(o, st, dev, hide=hide)
            with torch.amp.autocast("cuda", enabled=dev != "cpu"):
                land, total, _ = net(b)
            for keep, v in ((T, total), (L, land)):
                keep.append((v.float() * st["ys"] + st["ym"]).cpu().numpy().astype(np.float16))
    net.train()
    return np.concatenate(T), np.concatenate(L)


def quick_r2(D, rows, P, bs=512):
    """R2 for 6 leads x 3 gases over all cells that have a picture (the final scores come from score.py)"""
    e, s, s2, n = np.zeros((4, 6, 3))
    for a in range(0, len(rows), bs):
        o = D.get(rows[a : a + bs], "SCY")
        y = to_scale(o["Y"].astype(np.float32)).astype(np.float64)
        f = np.isfinite(y) & (o["S"].view(np.uint16) > 0).any(1)[:, None, None]
        y = np.where(f, y, 0)
        e += (np.where(f, y - P[a : a + bs].astype(np.float64), 0) ** 2).sum((0, 3, 4))
        s, s2, n = s + y.sum((0, 3, 4)), s2 + (y**2).sum((0, 3, 4)), n + f.sum((0, 3, 4))
    return np.where(n > 0, 1 - e / np.maximum(s2 - s**2 / np.maximum(n, 1), 1e-9), np.nan)


def test(D, net, st, te, dev, job):
    g = np.random.default_rng(job["fold"])
    same = {p: te[D.place[te] == p] for p in np.unique(D.place[te])}
    date = [g.choice(same[p][same[p] != i]) if len(same[p]) > 1 else i for i, p in zip(te, D.place[te])]
    date = np.array(date)  # another date of the same place
    place = np.array([g.choice(te) for _ in te])  # an image of another place
    bad = D.place[place] == D.place[te]
    while bad.any() and len(same) > 1:
        place[bad] = g.choice(te, bad.sum())
        bad = D.place[place] == D.place[te]
    R = {}
    tags = [("total", None), ("no past images", None), ("other place", place), ("other date", date)]
    for tag, other in tags + [("blue other date", date)] + ([("no S5P", None)] if job.get("s5") else []):
        P, L = predict(D, net, st, te, dev, tag=tag, other=other)
        for name, v in ((tag, P),) + ((("land only", L),) if tag == "total" else ()):
            r = quick_r2(D, te, v)
            log(
                job["name"],
                f"TEST {name:15s}",
                LEADS,
                "days |",
                " | ".join(f"{q} {r[:, k].round(3)}" for k, q in enumerate(GAS)),
            )
        R[tag.replace(" ", "_")] = P if tag == "total" else P[:, [0, 3]]
        if tag == "total":
            R["land"] = L
    np.savez(f"{OUT}/pred_{job['name']}.npz", rows=te, **R)


def train(job, gpu, end):
    name, fold, few, bs = job["name"], job["fold"], job.get("few"), job.get("batch", BATCH)
    epochs = job.get("epochs", EPOCHS)
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(fold)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(2)
    D = Data(job)
    train_places, test_places = split(D.z, job["split"], fold)
    g = np.random.default_rng(fold)
    tr, te = D.rows(train_places), D.rows(test_places)
    if few:  # a short trial run
        tr, te = g.permutation(tr)[:few], np.sort(g.permutation(te)[:few])
    scale = stats(D, tr, g)
    st = {k: torch.from_numpy(v).to(dev) for k, v in scale.items()}
    net = WorldNet(job["width"], job.get("s5", False)).to(dev)
    avg = copy.deepcopy(net).eval()  # running average of the weights: this is what gets tested and saved
    opt = torch.optim.AdamW(net.parameters(), RATE, weight_decay=DECAY)
    steps = max(len(one_pass(D.place, tr, np.random.default_rng(0))) // bs, 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=steps * epochs + 2, pct_start=0.15)
    sc = torch.amp.GradScaler("cuda", enabled=dev != "cpu")
    state = dict(net=net, avg=avg, opt=opt, sch=sch, sc=sc)
    ck, first, pieces, slow = f"{OUT}/ck_{name}.pt", 0, 1, 0.0
    old = [f for f in [ck] + glob.glob(f"{INPUT}/**/ck_{name}.pt", recursive=True) if os.path.exists(f)]
    if old:
        q = torch.load(old[0], map_location=dev, weights_only=False)
        for k, v in state.items():
            v.load_state_dict(q[k])
        first, pieces = q["pass"] + 1, q["pieces"]
        log(name, "continues at pass", first + 1)
    log(name, "on", dev, "| places train / test", len(train_places), len(test_places), "| images", len(tr), len(te))
    reader = ThreadPoolExecutor(2)
    for ep in range(first, epochs):
        ge = np.random.default_rng([0, fold, ep])
        order = one_pass(D.place, tr, ge)[: steps * bs].reshape(steps, -1)
        batches = [reader.submit(D.get, np.sort(i)) for i in order[:4]]  # read ahead while the GPU works
        losses, t0 = [], time.time()
        net.train()
        for k in range(steps):
            raw = batches.pop(0).result()
            if k + 4 < steps:
                batches.append(reader.submit(D.get, np.sort(order[k + 4])))
            aug = (int(ge.integers(4)), bool(ge.integers(2)))
            hide = torch.from_numpy(ge.random(bs) < HIDE_PAST)
            shift = torch.from_numpy((ge.normal(0, 0.07, bs) * (ge.random(bs) < 0.5)).astype(np.float32))
            while True:  # out of GPU memory: the same batch again in smaller pieces, same result
                try:
                    opt.zero_grad(set_to_none=True)
                    total = 0.0
                    for s in range(pieces):
                        j = slice(s * bs // pieces, (s + 1) * bs // pieces)
                        b, y = to_gpu({a: v[j] for a, v in raw.items()}, st, dev, aug, hide[j].to(dev))
                        sh = shift[j].to(dev)[:, None, None, None] / st["xs"]  # brightness must not identify a scene
                        b["x"] = b["x"] + sh * b["m"]
                        b["cell"] = b["cell"] + sh * (b["clear"] > 0).float()
                        b["Hm"] = b["Hm"] + sh * b["hok"]
                        with torch.amp.autocast("cuda", enabled=dev != "cpu"):
                            out = net(b)
                        loss, shown = loss_fn(out, y, b, st)
                        sc.scale(loss / pieces).backward()
                        total += float(shown) / pieces
                    break
                except torch.cuda.OutOfMemoryError:
                    b = y = out = loss = None
                    pieces *= 2
                    assert pieces <= bs, "one image does not fit"
                    torch.cuda.empty_cache()
                    log(name, "out of GPU memory: batch now in", pieces, "pieces")
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            sc.step(opt)
            sc.update()
            sch.step()
            losses.append(total)
            keep = min(0.999, (ep * steps + k + 1) / (ep * steps + k + 10))
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - keep)
        assert np.isfinite(np.nanmean(losses)), "training broke (not a number)"
        q = {k: v.state_dict() for k, v in state.items()}
        torch.save({**q, "pass": ep, "pieces": pieces}, ck + ".new")
        os.replace(ck + ".new", ck)
        slow = max(slow, time.time() - t0)
        log(
            name,
            f"pass {ep + 1}/{epochs} loss {np.nanmean(losses):.3f} | {len(order) * bs / (time.time() - t0):.0f} images a second",
        )
        if ep + 1 < epochs and time.time() + 1.3 * slow > end:
            log(name, "time limit: saved, can continue later")
            return
    if len(te):
        test(D, avg, st, te, dev, job)
    info = dict(job=job, train_places=train_places.tolist(), test_places=test_places.tolist())
    torch.save(dict(model=avg.state_dict(), stats=scale, **info), f"{OUT}/world_{name}.pt")
    os.remove(ck)
    log(name, "finished")


# ---------- all networks ----------
def worker(gpu, jobs, end, bad):
    while True:
        try:
            job = jobs.get(timeout=3)
        except queue.Empty:
            return
        if time.time() > end:
            log(job["name"], "not started: time limit")
            continue
        try:
            train(job, gpu, end)
        except Exception:
            log("FAILED", job["name"], traceback.format_exc())
            bad.put(job["name"])


def show_gpu_use(every=300):
    """prints how busy each GPU really is"""
    ask = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]

    def go():
        V, t = [], time.time()
        while True:
            time.sleep(5)
            try:
                r = subprocess.run(ask, capture_output=True, text=True, timeout=20).stdout.split()
                V.append([int(q) for q in r])
            except Exception:
                continue
            if time.time() - t > every:
                log("GPU busy, mean %:", np.mean(V, 0).round().astype(int).tolist())
                V, t = [], time.time()

    if torch.cuda.is_available():
        threading.Thread(target=go, daemon=True).start()


def run(jobs, hours):
    end, gpus = time.time() + hours * 3600, max(torch.cuda.device_count(), 1)
    files = ["meta.npz", "meta_new.npz", "h_med.npy", "h_std.npy", "prep.npz", "fine_mean.npy", "fine_last.npy"]
    files += ["so2_month.npy"] + part_names("XSCY")
    if any(j.get("s5") for j in jobs):
        files += ["s5_today.npy", "so2_tomorrow.npy"]
    copy_to_local(files)
    log("GPUs", torch.cuda.device_count(), "| CPU cores", os.cpu_count())
    show_gpu_use()
    c = mp.get_context("spawn")
    todo, bad = c.Queue(), c.Queue()
    for j in jobs:
        todo.put(j)
    time.sleep(1)
    W = [c.Process(target=worker, args=(i, todo, end, bad)) for i in range(gpus)]
    [w.start() for w in W]
    [w.join() for w in W]
    assert bad.empty() and not any(w.exitcode for w in W), "a network failed, see above"
    left = [j["name"] for j in jobs if not os.path.exists(f"{OUT}/world_{j['name']}.pt")]
    log(*(["NOT FINISHED:"] + left if left else ["ALL DONE"]))
