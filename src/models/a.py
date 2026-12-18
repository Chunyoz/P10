"""D31-A dual-tower spectral encoder and native measurement heads."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..features.spectra import EDGES


class GainReference(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(10, 16))
        self.register_buffer("loc", torch.zeros(10, 2, 16))
        self.register_buffer("scale", torch.ones(10, 2, 16))
        self.register_buffer("width", torch.from_numpy(np.log(np.diff(EDGES) / 512.0).astype("f")))
        self.register_buffer(
            "offset", torch.tensor([0.0] + [np.log(2.0)] * 9, dtype=torch.float32)[:, None]
        )

    def forward(self, x):
        long = x[..., 0, :] - self.loc[:, 0]
        short = x[..., 1:, :] - self.loc[:, 1:, :]
        ref = (long * self.logits.softmax(1)).sum(-1, keepdims=True)
        long, short = long - ref, short - ref.unsqueeze(-2)
        return (long / self.scale[:, 0]).clamp(-12, 12), (short / self.scale[:, 1:, :]).clamp(
            -12, 12
        )


class ResidualTF(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(4, d),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
            nn.GroupNorm(4, d),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.layers(x)


class SensorTower(nn.Module):
    def __init__(self, channels, d=16):
        super().__init__()
        self.stem = nn.Conv2d(channels * 2, d, 1)
        self.block = nn.Sequential(ResidualTF(d), ResidualTF(d))
        self.att = nn.Conv2d(d, 1, 1)
        self.out = nn.Sequential(nn.Linear(d * 16, 96), nn.LayerNorm(96), nn.GELU())

    def forward(self, long, short):
        both = torch.cat([long.unsqueeze(2).expand_as(short), short], 1).contiguous(
            memory_format=torch.channels_last
        )
        z = self.block(self.stem(both))
        pool = (z * self.att(z).softmax(2)).sum(2)
        return self.out(pool.flatten(1))


class Measurement(nn.Module):
    def __init__(self, c, other):
        super().__init__()
        self.local = nn.Linear(96, 4)
        self.base = nn.Sequential(nn.Linear(other * 16, 48), nn.GELU(), nn.Linear(48, c * 16))
        self.bias = nn.Parameter(torch.empty(2, c * 16).normal_(std=0.05))
        self.effect = nn.Parameter(torch.empty(2, c * 16).normal_(std=0.05))
        self.std = nn.Parameter(torch.zeros(c * 16))
        self.register_buffer(
            "states", torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        )

    def loss(self, z, own, extra, label):
        raw, amp = self.local(z).chunk(2, -1)
        s = self.states
        lp = F.logsigmoid(raw) @ s.T + F.logsigmoid(-raw) @ (1.0 - s.T)
        n = len(label)
        ii = torch.arange(n, device=z.device)
        pub = lp[:n].mean(1)[ii, label].mean()
        pred = (
            self.base(extra)[:, :, None, :]
            + s @ self.bias
            + (F.softplus(amp)[:, :, None, :] * s) @ self.effect
        )
        scale = 0.15 + F.softplus(self.std)
        ll = -(
            scale.log()
            + 1.5 * torch.log1p(0.5 * ((own.flip(1)[:, :, None, :] - pred) / scale).square())
        ).mean(-1)
        real = ll[:n].mean(1)[ii, label].mean()
        mixed = (lp[n:].exp() * ll[n:]).sum(-1).mean()
        return -pub - 0.4 * (real + mixed)


class AEncoder(nn.Module):
    """D31-A only, with the original native measurement heads."""

    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.front = GainReference()
        self.tower = nn.ModuleList(
            [SensorTower(c).to(memory_format=torch.channels_last) for c in (4, 6)]
        )
        self.aux = nn.ModuleList([Measurement(4, 6), Measurement(6, 4)])

    def encode(self, x):
        batch = len(x)
        long, short = self.front(x.flatten(0, 1))
        sides = [
            net(a, b)
            for net, a, b in zip(self.tower, long.split((4, 6), 1), short.split((4, 6), 1))
        ]
        return torch.cat(sides, -1).reshape(batch, 2, 192)

    def project(self, x):
        return self.encode(x).mean(1)

    def original(self, h):
        return torch.cat([head.local(v)[..., :2] for head, v in zip(self.aux, h.split(96, -1))], -1)

    def forward(self, x):
        return self.original(self.project(x))

    def objective(self, x, amount, labels):
        log_energy = (x[:, :, :, 0] + self.front.width).logsumexp(-1, keepdim=True).unsqueeze(-2)
        noisy = x + F.softplus(log_energy + amount + self.front.offset - x)
        h = self.encode(noisy)
        long, _ = self.front(x.flatten(0, 1))
        targets = tuple(side.detach().reshape(len(x), 2, -1) for side in long.split((4, 6), 1))
        return sum(
            head.loss(z, own, other, y)
            for z, own, other, head, y in zip(
                h.split(96, -1), targets, reversed(targets), self.aux, [labels // 4, labels % 4]
            )
        )
