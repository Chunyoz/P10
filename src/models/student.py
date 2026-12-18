"""Deployment-only frozen R00 encoders and four-bit linear student."""

import torch
from torch import nn
from ..features.scaling import apply_scale


class P10Student(nn.Module):
    """Independent raw-window deployment: two frozen R00 feature encoders and 192-to-4 head."""

    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(own, 96), nn.LayerNorm(96), nn.GELU()) for own in (160, 240)
        )
        self.head = nn.Linear(192, 4)
        self.register_buffer("target_median", torch.zeros(400))
        self.register_buffer("target_scale", torch.ones(400))
        self.register_buffer("feature_mean", torch.zeros(192))
        self.register_buffer("feature_std", torch.ones(192))

    def forward(self, padded_spectra):
        x = apply_scale(padded_spectra, (self.target_median, self.target_scale), 12)
        z = torch.cat([enc(v).mean(1) for enc, v in zip(self.encoders, x.split((160, 240), -1))], 1)
        return self.head((z - self.feature_mean) / self.feature_std)
