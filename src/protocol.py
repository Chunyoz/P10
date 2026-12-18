"""Fixed P10 budgets, class order and physical codebook."""

import torch


BIT_WEIGHTS = (8, 4, 2, 1)
KNOWN_CODES = {
    "cs5": (0, 8, 4, 2, 1),
    "h1": (8, 4, 2, 1),
}
ANONYMOUS_SLOTS = 3
WINDOW_SHAPE = (2048, 10)
SAMPLE_RATE = 5000

BUDGET = {"b01": 7000, "r00": 9000, "a": 4096, "student": 2000}


def codebook(device="cpu"):
    return (
        (torch.arange(16, device=device)[:, None] & torch.tensor(BIT_WEIGHTS, device=device))
        .ne(0)
        .float()
    )
