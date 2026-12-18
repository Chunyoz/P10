"""B01 spectral comparison encoder and raw four-bit left evidence."""

import torch
from torch import nn
from torch.nn import functional as F


class B01(nn.Module):
    def __init__(self):
        super().__init__()
        # Preserve the historical B01 parameter initialization order.
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.GELU()) for _ in range(4)
        )
        self.names = nn.ModuleList(nn.Linear(32, 4) for _ in range(4))
        self.sensitivity = nn.Parameter(torch.zeros(4, 32))
        self.boundary = nn.Parameter(torch.tensor(1.0))
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(16, 331), nn.LayerNorm(331), nn.GELU(), nn.Linear(331, 32))
            for _ in range(4)
        )

    def encode(self, x):
        return torch.stack([block(x[:, i]) for i, block in enumerate(self.blocks)], 1)

    def bits(self, h):
        return torch.stack([head(h[:, i]) for i, head in enumerate(self.names)], 1).mean(1)

    def agreement(self, a, b):
        return self.boundary - ((a - b).square() * F.softplus(self.sensitivity)).sum((1, 2)) / 4
