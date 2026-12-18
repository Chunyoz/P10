"""Shared training runtime, device selection and atomic saving."""

import os
from pathlib import Path
import numpy as np
import torch


def as_device(requested):
    if requested == "auto":
        requested = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable.")
    return device


def cpu_state(model):
    return {name: t.detach().cpu() for name, t in model.state_dict().items()}


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.pt")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def mean_loss(name, step, total, loss):
    if step in (1, total) or step % 500 == 0:
        value = float(loss.detach().cpu())
        if not np.isfinite(value):
            raise ArithmeticError(f"{name} nonfinite loss at step {step}")
        print(f"{name}: {step}/{total} loss={value:.6f}", flush=True)


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
