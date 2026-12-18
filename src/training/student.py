"""Frozen-feature P10 student fitting and portable deployment assembly."""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..protocol import codebook
from ..inputs.sampling import right_draws
from ..models.student import P10Student
from .runtime import mean_loss


def train_student(z, target, group, label, known_codes, seed, steps, profile):
    """Zero-initialized 772-parameter head. Equal public and anonymous BCE terms."""
    public = label[group] >= 0
    mu = z[public].astype("d").mean(0).astype("f")
    std = z[public].astype("d").std(0).clip(1e-6).astype("f")
    x = torch.from_numpy((z - mu) / std)
    target = torch.from_numpy(np.asarray(target, dtype=np.float32))
    truth = torch.zeros(len(x), 4, dtype=torch.float32)
    truth[torch.as_tensor(public)] = codebook()[
        torch.as_tensor(known_codes)[torch.as_tensor(label[group[public]])]
    ]
    draws = right_draws(group, label, seed + 120017, steps, len(known_codes))
    n_public = len(known_codes) * 5
    torch.manual_seed(seed)
    head = nn.Linear(192, 4)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4
    )
    for i, ids in enumerate(torch.from_numpy(draws)):
        l, u = ids[:n_public], ids[n_public:]
        # H1's historical equal-weight reduction and the CS5 registered
        # per-window-then-average reduction use the same BCE objective.
        if profile == "h1":
            loss = F.binary_cross_entropy_with_logits(
                head(x[l]), truth[l]
            ) + F.binary_cross_entropy_with_logits(head(x[u]), target[u])
        else:
            pub_loss = F.binary_cross_entropy_with_logits(
                head(x[l]), truth[l], reduction="none"
            ).mean(1)
            anon_loss = F.binary_cross_entropy_with_logits(
                head(x[u]), target[u], reduction="none"
            ).mean(1)
            loss = pub_loss.sum() / len(l) + anon_loss.sum() / len(u)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(p.grad.isfinite().all() for p in head.parameters()):
            raise ArithmeticError("Nonfinite student gradient.")
        optimizer.step()
        mean_loss("P10 student", i + 1, steps, loss)
    return head.eval(), mu, std, hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()


def make_student(r00, r00_scale, head, mu, std):
    result = P10Student()
    for enc, part in zip(result.encoders, r00):
        enc.load_state_dict(part.encoder[:3].state_dict())
        enc.requires_grad_(False)
    result.head.load_state_dict(head.state_dict())
    result.target_median.copy_(r00_scale[0])
    result.target_scale.copy_(r00_scale[1])
    result.feature_mean.copy_(torch.as_tensor(mu))
    result.feature_std.copy_(torch.as_tensor(std))
    return result.eval()
