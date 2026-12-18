"""Opposite parity-fold BP posterior-to-four-bit targets."""

import numpy as np
import torch
from ..protocol import codebook
from ..inputs.sampling import group_mean
from .catalog import emission, select_catalog, state_scores
from .belief_propagation import posterior


def soft_targets(left, a_native, group, label, known_codes, profile, tree, catalog=None):
    """Build opposite parity-fold four-bit soft labels from source groups only."""
    g = torch.as_tensor(group, dtype=torch.long)
    y = np.asarray(label)
    coarse = emission(left, known_codes)
    if catalog is None:
        catalog = select_catalog(coarse, g, torch.as_tensor(y), known_codes, profile)
    e = state_scores(coarse, a_native, catalog, len(known_codes))
    counts = np.bincount(group)
    fold = torch.as_tensor((np.arange(len(group)) - (counts.cumsum() - counts)[group]) % 2)
    posts = []
    for v in (0, 1):
        chosen = fold == v
        evidence = group_mean(e[chosen], g[chosen]).double().numpy()
        posts.append(torch.from_numpy(posterior(evidence, y, tree)).float())
    pi = torch.stack(posts)
    if not torch.isfinite(pi).all() or (pi.sum(-1) - 1).abs().max() > 2e-6:
        raise ArithmeticError("Invalid tree posterior.")
    known = torch.as_tensor(y >= 0)
    target_anchor = torch.nn.functional.one_hot(torch.as_tensor(y[y >= 0]), len(catalog)).to(
        pi.dtype
    )
    if not torch.equal(pi[:, known], target_anchor[None].expand(2, -1, -1)):
        raise ArithmeticError("Public anchor posterior was changed.")
    target = (pi @ codebook()[catalog]).clamp(0, 1)[1 - fold, g]
    return target.numpy(), catalog.numpy(), pi.numpy()
