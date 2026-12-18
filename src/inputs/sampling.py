"""Registered acquisition-group sampling and group-equal aggregation."""

import numpy as np
import torch


def group_mean(values, groups):
    counts = groups.bincount()
    result = values.new_zeros((len(counts), *values.shape[1:]))
    divisor = counts.view((-1,) + (1,) * (values.ndim - 1))
    return result.index_add_(0, groups, values) / divisor


def right_draws(group, label, seed, steps, n_known):
    """Five windows per public fault and one per 32 distinct anonymous groups."""
    rng = np.random.default_rng(seed)
    sizes = np.bincount(group)
    starts = sizes.cumsum() - sizes
    pools = [np.flatnonzero(label == c) for c in range(n_known)]
    anonymous = np.flatnonzero(label < 0)
    rows = []
    for _ in range(steps):
        chosen = np.r_[
            np.concatenate([rng.choice(p, 5) for p in pools]),
            rng.choice(anonymous, 32, replace=False),
        ]
        rows.append(starts[chosen] + rng.integers(sizes[chosen]))
    return np.stack(rows)


def pair_schedule(group, label, seed, steps, n_known, device):
    """Original B01 public acquisition pairs and within-anonymous-group views."""
    rng = np.random.default_rng(seed)
    sizes = np.bincount(group)
    starts = sizes.cumsum() - sizes
    pools = [np.flatnonzero(label == c) for c in range(n_known)]
    anonymous = np.flatnonzero(label < 0)
    first = np.repeat(np.arange(n_known), 6)
    different = np.arange(len(first)) % 2 == 1
    schedules = []
    for _ in range(steps):
        second = first.copy()
        second[different] = (first[different] + rng.integers(1, n_known, different.sum())) % n_known
        left, right = [], []
        for i, j in zip(first, second):
            if i == j:
                a, b = rng.choice(pools[i], 2, replace=False)
            else:
                a, b = rng.choice(pools[i]), rng.choice(pools[j])
            left.append(a)
            right.append(b)
        ia = starts[left] + rng.integers(sizes[left])
        ib = starts[right] + rng.integers(sizes[right])
        u = rng.choice(anonymous, 26, replace=False)
        off = rng.integers(sizes[u])
        off2 = (off + rng.integers(1, sizes[u])) % sizes[u]
        schedules.append(np.r_[left, right, ia, ib, starts[u] + off, starts[u] + off2])
    schedule = np.stack(schedules).astype(np.int32)
    public_count = len(first) * 2
    capacity = max(len(np.unique(row[:public_count])) for row in schedule)
    width = int(sizes[label >= 0].max())
    offsets = np.arange(width)
    group_rows = np.empty((steps, capacity), dtype=np.int32)
    pair_rows = np.empty((steps, public_count), dtype=np.int32)
    for i, row in enumerate(schedule):
        legal, reverse = np.unique(row[:public_count], return_inverse=True)
        group_rows[i] = np.pad(legal, (0, capacity - len(legal)), mode="edge")
        pair_rows[i] = reverse
    indices = starts[:, None] + np.minimum(offsets, sizes[:, None] - 1)
    weights = (offsets < sizes[:, None]).astype(np.float32) / sizes[:, None].astype(np.float32)
    return tuple(
        torch.as_tensor(a, device=device)
        for a in (schedule, group_rows, pair_rows, indices, weights)
    )
