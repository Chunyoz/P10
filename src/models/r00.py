"""R00 mechanical and electrical response encoders and frozen features."""

import torch
from torch import nn


class ResponseSystem(nn.Module):
    """Native R00: two logits and two amplitude parameters per side."""

    def __init__(self, own, other):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(own, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 4)
        )
        self.baseline = nn.Sequential(nn.Linear(other, 48), nn.GELU(), nn.Linear(48, own))
        self.offset = nn.Parameter(torch.empty(2, own).normal_(std=0.05))
        self.effect = nn.Parameter(torch.empty(2, own).normal_(std=0.05))
        self.noise = nn.Parameter(torch.zeros(own))
        self.register_buffer("mask", torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]))


def r00_model():
    return nn.ModuleList((ResponseSystem(160, 240), ResponseSystem(240, 160)))


def r00_hidden(model, x):
    return torch.cat(
        [part.encoder[:3](v).mean(1) for part, v in zip(model, x.split((160, 240), -1))], 1
    )
