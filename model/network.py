"""WorldNet: a convolutional network with two branches.
land branch   red to shortwave bands only (no blue) -> what this land normally has
full branch   all 15 band layers -> what the other bands add
Model 2 also gets 15 maps made from Sentinel-5P (s5=True). Output: 6 leads x 3 gases x 20 x 20 cells, and an uncertainty.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import LAND, N_BANDS

BLUE_DETAIL = {0, 1, 2, 3, 4, 5, 84, 85, 86, 87, 88, 89, 90, 91}  # 30 m numbers made from the blue band
DETAIL_LAND = [k for k in range(181) if k not in BLUE_DETAIL]
LARGE, SMALL = (48, 96, 192), (32, 64, 128)  # 3.1 and 1.5 million weights
DROP = 0.1


class Block(nn.Module):
    def __init__(self, c, k=7, d=1):
        super().__init__()
        self.a = nn.Conv2d(c, c, k, padding=d * (k // 2), dilation=d, groups=c)
        self.n = nn.GroupNorm(1, c)
        self.b, self.c = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(3 * c, c, 1)
        self.g = nn.Parameter(torch.full((1, c, 1, 1), 0.1))
        self.d = nn.Dropout2d(DROP)

    def forward(self, x):
        return x + self.d(self.g * self.c(F.gelu(self.b(self.n(self.a(x))))))


class Encoder(nn.Module):
    """1x1 layers on log bands can form any ratio or product of bands -> 80 -> 40 -> 20 cells, joined with the cell
    values, their spread and the past images -> wide context"""

    def __init__(self, bands, cell_numbers, w):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(bands, 64, 1), nn.GELU(), nn.Conv2d(64, 64, 1), nn.GELU(), nn.Conv2d(64, w[0], 1)
        )
        self.d1 = nn.Sequential(nn.Conv2d(w[0] + 1, w[1], 2, 2), Block(w[1]), Block(w[1]))
        self.d2 = nn.Sequential(nn.Conv2d(w[1], w[2], 2, 2), Block(w[2]), Block(w[2]))
        self.px = nn.Conv2d(2 * w[0], w[2], 1)
        self.cell = nn.Sequential(nn.Conv2d(cell_numbers, w[2], 1), nn.GELU(), nn.Conv2d(w[2], w[2], 1))
        self.ctx = nn.Sequential(Block(w[2], 5), Block(w[2], 5, 2), Block(w[2], 5, 3))
        self.gl = nn.Conv2d(w[2], w[2], 1)
        self.out = nn.GroupNorm(1, w[2])

    def forward(self, x, mask, cell):
        h = self.mix(x) * mask
        k = F.avg_pool2d(mask, 4).clamp(min=0.05)
        mean = F.avg_pool2d(h, 4) / k
        spread = (F.avg_pool2d(h.float() ** 2, 4) / k - mean.float() ** 2).clamp(min=0).add(1e-4).sqrt()
        z = self.d2(self.d1(torch.cat([h, mask], 1))) + self.px(torch.cat([mean, spread], 1)) + self.cell(cell)
        return self.out(self.ctx(z + self.gl(z.mean((2, 3), keepdim=True))))


class WorldNet(nn.Module):
    def __init__(self, width=LARGE, s5=False):
        super().__init__()
        self.n5 = 15 if s5 else 0
        self.land = Encoder(len(LAND), 5 * len(LAND) + 2 + len(DETAIL_LAND) + 1, width)
        self.full = Encoder(N_BANDS, 5 * N_BANDS + 2 + 182 + self.n5, width)
        head = lambda i: nn.Sequential(
            nn.Conv2d(i + 4, 160, 1), nn.GELU(), nn.Dropout2d(DROP), nn.Conv2d(160, 36, 1)
        )  # + 4 sun numbers; 36 = value and uncertainty x 6 leads x 3 gases
        self.hl, self.hf = head(width[2]), head(2 * width[2] + self.n5)

    def forward(self, b):
        sun = b["sun"][:, :, None, None].expand(-1, -1, 20, 20)
        cells = lambda i: [b[k][:, i] for k in ("cell", "S", "Hm", "Hs", "Hd")] + [b["hok"], b["clear"]]
        s5 = [b["s5"]] if self.n5 else []
        c_land = torch.cat(cells(LAND) + [b["F"][:, DETAIL_LAND], b["fok"]], 1)
        c_full = torch.cat(cells(list(range(N_BANDS))) + [b["F"], b["fok"]] + s5, 1)
        u = self.land(b["x"][:, LAND], b["m"], c_land)
        v = self.full(b["x"], b["m"], c_full)
        land = self.hl(torch.cat([u, sun], 1)).view(-1, 2, 6, 3, 20, 20)
        rest = self.hf(torch.cat([u.detach(), v] + s5 + [sun], 1)).view(-1, 2, 6, 3, 20, 20)
        return land[:, 0], land[:, 0].detach() + rest[:, 0], rest[:, 1]  # land only, total, log variance


def loss_fn(out, y, b, st):
    land, total, lv = (q.float() for q in out)
    f = torch.isfinite(y).float()
    y = ((torch.nan_to_num(y)).clamp(st["lo"], st["hi"]) - st["ym"]) / st["ys"]
    day_weight = torch.ones_like(y[:, :, :, :1, :1])
    day_weight[:, :, 1, 0, 0] = b["wso2"]  # noisy SO2 days count less
    w = f * b["wt"][:, :, None] * day_weight
    n = w.sum((0, 3, 4)).clamp(min=1)
    mse = lambda p: (((p - y) ** 2 * w).sum((0, 3, 4)) / n).mean()
    lv = lv.clamp(-6, 4)
    nll = ((((total.detach() - y) ** 2) * torch.exp(-lv) + lv) * w).sum((0, 3, 4)) / n
    return mse(total) + 0.5 * mse(land) + 0.05 * nll.mean(), mse(total).detach()
