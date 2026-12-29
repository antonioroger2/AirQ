"""Reads batches from disk (never the whole set) and turns them into network inputs on the GPU.
INPUT    Sentinel-2 bands, spread inside each cell, 30 m detail, the place's own past images, four sun numbers.
         Model 2 only: Sentinel-5P up to today.
NEVER    weather, latitude / longitude, country, land-use maps, power plants. Sentinel-5P is the label."""

import numpy as np
import torch
import torch.nn.functional as F

from common import LEADS, TMP, dates, load_meta, part_file, to_scale


class Data:
    def __init__(self, job):
        load = lambda f: np.load(f"{TMP}/{f}.npy", mmap_mode="r")
        self.job, self.z = job, load_meta()
        z = self.z
        self.part, self.row, self.place = (z[k].astype(int) for k in ("part", "row", "place"))
        self.sun = np.load(f"{TMP}/prep.npz")["sun"]
        self.M = {
            (int(p), k): np.load(part_file(int(p), k), mmap_mode="r") for p in np.unique(self.part) for k in "XSCY"
        }
        self.so2, self.med, self.std, self.F = (load(f) for f in ("so2_month", "h_med", "h_std", "fine_mean"))
        assert len(self.so2) == (self.place < z["n_old"]).sum() and len(self.med) == len(self.row) == len(self.sun)
        self.detail_ok = z["day"] > np.load(f"{TMP}/fine_last.npy")[self.place]  # detail images must be older
        if job.get("s5"):
            self.s5, self.so2_tomorrow = load("s5_today"), load("so2_tomorrow")
            assert len(self.s5) == len(self.so2_tomorrow) == len(self.place)
        noise = z["noise"][:, 1]
        noise = np.where(np.isfinite(noise), noise, np.nanmedian(noise))
        t = (dates(z["day"]) - np.datetime64(str(z["first_day"]))).astype(int)
        j = np.clip(t[:, None] + np.array(LEADS)[None], 0, len(noise) - 1)
        self.wso2 = np.clip((np.nanmedian(noise) / noise[j]) ** 2, 0.3, 3).astype(np.float32)

    def rows(self, places):
        return np.flatnonzero(np.isin(self.place, places) & ~self.z["unsure"])

    def get(self, i, keys="XSCY"):
        """raw arrays of the images i"""
        o = {}
        for k in keys:
            a = None
            for p in np.unique(self.part[i]):
                q = np.flatnonzero(self.part[i] == p)
                v = self.M[int(p), k][self.row[i][q]]
                a = np.empty((len(i), *v.shape[1:]), v.dtype) if a is None else a
                a[q] = v
            if k == "Y":  # corrected SO2 labels of the first set; the new places already have them
                q = np.flatnonzero(i < len(self.so2))
                a[q, :, 1] = self.so2[i[q]]
            o[k] = a.view(np.int16) if a.dtype == np.uint16 else a
        o["Hm"], o["Hs"], o["w"] = self.med[i], self.std[i], self.wso2[i]
        o["sun"] = self.sun[i] if self.job.get("sun", True) else np.zeros_like(self.sun[i])
        o["F"] = np.array(self.F[self.place[i]])
        o["F"][~self.detail_ok[i]] = np.nan
        if self.job.get("s5"):
            o["S5"] = np.array(self.s5[i])
            if "Y" in o:  # Model 2's answers start tomorrow, so today's reading cannot give them away
                o["Y"] = np.array(o["Y"])
                o["Y"][:, 0] = np.nan
                o["Y"][:, 1:3, 1] = self.so2_tomorrow[i]
        return o


def s5_channels(q, st, train):
    """9 maps (today, 30-day mean, share of the 30 days with a reading; three gases each) -> 15 channels.
    In training S5P is sometimes hidden, so the network keeps learning from Sentinel-2"""
    v, f = q[:, :6], torch.isfinite(q[:, :6]).float()
    share = torch.nan_to_num(q[:, 6:])
    m, s = (st[k][:, 1].repeat(1, 2, 1, 1) for k in ("ym", "ys"))
    keep = torch.ones(len(q), 1, 1, 1, device=q.device)
    if train:
        u = torch.rand(2, len(q), 1, 1, 1, device=q.device)
        keep = (u[0] > 0.15).float()  # all of S5P
        today = (u[1] > 0.1).float()  # only today's reading
        f = f * torch.cat([today.expand(-1, 3, -1, -1), torch.ones_like(keep).expand(-1, 3, -1, -1)], 1)
    f = f * keep
    return torch.cat([((torch.nan_to_num(v) - m) / s).clamp(-8, 8) * f, f, share * keep], 1)


def to_gpu(o, st, dev, aug=None, hide=None):
    """raw arrays -> network inputs. aug = (quarter turns, flip) in training; hide = images whose past is hidden"""
    t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True) for k, v in o.items()}
    unsigned = lambda v: (v.int() & 0xFFFF).float()
    X = unsigned(t["X"])
    m = (X > 0).all(1, keepdim=True).float()
    x = ((X.clamp(min=1) / 4e4).log() - st["xm"]) / st["xs"] * m
    k = F.avg_pool2d(m, 4)
    has = (k > 0).float()
    cell = F.avg_pool2d(x, 4) / k.clamp(min=0.05)
    S = (unsigned(t["S"]) / 1e4 - st["sm"]) / st["ss"]
    Hm, Hs = (t["Hm"].float() - st["xm"]) / st["xs"], (t["Hs"].float() - st["hm"]) / st["hs"]
    ok = (torch.isfinite(Hm).all(1, keepdim=True) & torch.isfinite(Hs).all(1, keepdim=True)).float()
    if hide is not None:
        ok = ok * (~hide).float()[:, None, None, None]
    Hm, Hs = torch.nan_to_num(Hm) * ok, torch.nan_to_num(Hs) * ok
    clear = F.avg_pool2d(t["C"].float()[:, None] / 16, 4)
    b = dict(
        x=x,
        m=m,
        cell=cell.clamp(-8, 8),
        S=S.clamp(-8, 8) * has,
        Hm=Hm.clamp(-8, 8),
        Hs=Hs.clamp(-8, 8),
        Hd=(cell - Hm).clamp(-8, 8) * ok * has,
        hok=ok,
        clear=clear,
        sun=t["sun"],
    )
    D = t["F"].float()
    fok = torch.isfinite(D).all(1, keepdim=True).float()
    if aug is not None:
        fok = fok * (torch.rand(len(D), 1, 1, 1, device=D.device) > 0.2).float()
    b["F"], b["fok"] = ((torch.nan_to_num(D) - st["fm"]) / st["fs"]).clamp(-8, 8) * fok, fok
    if "S5" in t:
        b["s5"] = s5_channels(t["S5"].float(), st, aug is not None)
    y = None
    if "Y" in t:
        y = to_scale(t["Y"].float(), torch)
        b["wt"], b["wso2"] = clear.clamp(0.1, 1) * has, t["w"]
    if aug is not None:
        turn = lambda q: torch.rot90(q.flip(-1) if aug[1] else q, aug[0], (-2, -1))
        b = {n: turn(v) if v.dim() == 4 else v for n, v in b.items()}
        y = None if y is None else turn(y)
    return b, y


def stats(D, tr, g):
    """means and spreads used for scaling, from training places only"""
    i = np.sort(g.choice(tr, min(800, len(tr)), replace=False))
    o = D.get(i)
    X = o["X"].view(np.uint16)[:, :, ::4, ::4].astype(np.float32)
    x = np.where((X > 0).all(1, keepdims=True), np.log(np.maximum(X, 1) / 4e4), np.nan)
    S = np.where(np.isfinite(x).any((2, 3))[:, :, None, None], o["S"].view(np.uint16).astype(np.float32) / 1e4, np.nan)
    band = lambda v: (
        np.nanmean(v, (0, 2, 3))[None, :, None, None],
        np.nanstd(v, (0, 2, 3))[None, :, None, None] + 1e-3,
    )
    r = dict(zip(("xm", "xs", "sm", "ss", "hm", "hs"), (*band(x), *band(S), *band(o["Hs"].astype(np.float32)))))
    Y = to_scale(o["Y"].astype(np.float32))
    lo, hi = (np.nanpercentile(Y, p, (0, 3, 4))[None, :, :, None, None] for p in (0.2, 99.8))
    Yc = np.clip(Y, lo, hi)
    mean, sd = (
        np.nanmean(Yc, (0, 3, 4))[None, :, :, None, None],
        np.nanstd(Yc, (0, 3, 4))[None, :, :, None, None] + 1e-3,
    )
    empty = ~np.isfinite(sd) | ~np.isfinite(mean)  # a lead without answers (Model 2, same day)
    for n, v, e in (("lo", lo, -12), ("hi", hi, 12), ("ym", mean, 0), ("ys", sd, 1)):
        r[n] = np.where(empty, e, v)
    f = o["F"].astype(np.float32)
    r["fm"] = np.nan_to_num(np.nanmean(f, (0, 2, 3)))[None, :, None, None]
    r["fs"] = np.nan_to_num(np.nanstd(f, (0, 2, 3)))[None, :, None, None] + 1e-3
    return {k: np.asarray(v, np.float32) for k, v in r.items()}
