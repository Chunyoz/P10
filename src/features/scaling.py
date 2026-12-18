"""Source-only group-equal normalization."""

import numpy as np
import torch
from ..inputs.sampling import group_mean


def fit_scale(x, groups, floor):
    """Group-equal training-only median and interquartile scale."""
    quantiles = torch.quantile(group_mean(x, groups), x.new_tensor([0.25, 0.5, 0.75]), dim=0)
    lo, median, hi = quantiles.unbind()
    return median, (hi - lo).clamp_min(floor)


def apply_scale(x, stats, clip):
    median, scale = stats
    return ((x - median) / scale).clamp(-clip, clip)


def a_scale(data, group):
    pair = np.stack([data[:, :, :, 0, :], data[:, :, :, 1:, :].mean(3, dtype="d").astype("f")], 3)
    counts = np.bincount(group)
    starts = np.r_[0, counts.cumsum()[:-1]]
    values = np.add.reduceat(pair.mean(1).astype("d"), starts, axis=0) / counts[:, None, None, None]
    median = np.median(values, axis=0).astype("f")
    centered = values - median
    centered = centered - centered[:, :, :1].mean(-1, keepdims=True)
    lo, hi = np.quantile(centered, [0.25, 0.75], axis=0)
    return torch.from_numpy(median), torch.from_numpy((hi - lo).clip(0.20).astype("f"))
