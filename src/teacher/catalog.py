"""E0 candidate catalog and left/right local evidence."""

import numpy as np
import torch
from ..protocol import ANONYMOUS_SLOTS, codebook
from ..inputs.sampling import group_mean


def emission(left, known_codes):
    logits = left @ codebook(left.device).T
    result = torch.empty_like(logits)
    known = torch.isin(
        torch.arange(16, device=left.device), torch.as_tensor(known_codes, device=left.device)
    )
    for mask in (known, ~known):
        result[:, mask] = logits[:, mask].log_softmax(1) + mask.sum().log()
    return result


def select_catalog(coarse, groups, labels, known_codes, profile):
    """E0: select the three codes using mean anonymous source left evidence only."""
    other = np.array([c for c in range(16) if c not in known_codes])
    scores = group_mean(coarse, groups)[labels < 0][:, other].mean(0)
    if profile == "h1":
        # Historical H1 uses stable score order with numeric tie-break, then ascending codes.
        selected = np.sort(other[np.lexsort((other, -scores.cpu().numpy()))[:ANONYMOUS_SLOTS]])
    else:
        selected = other[scores.argsort(descending=True)[:ANONYMOUS_SLOTS].cpu().numpy()]
    return torch.as_tensor([*known_codes, *selected], dtype=torch.long, device=coarse.device)


def state_scores(coarse, a_native, catalog, n_known):
    result = coarse[:, catalog].clone()
    book = codebook(result.device)[catalog[n_known:]]
    result[:, n_known:] = (a_native @ book.T).log_softmax(1) + result[:, n_known:].logsumexp(
        1, keepdim=True
    )
    return result
