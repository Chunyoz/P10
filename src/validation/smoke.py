"""Tiny synthetic engineering check using temporary files."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from ..protocol import KNOWN_CODES, BIT_WEIGHTS
from ..inputs.schema import load_source
from ..training.pipeline import train_p10
from ..deployment.predict import predict_file, load_student, predict_windows


def smoke_test():
    """Tiny synthetic end-to-end check; never used as accuracy evidence."""
    rng = np.random.default_rng(2026121201)
    known = KNOWN_CODES["cs5"]
    # Two public acquisitions per class, 32 anonymous acquisitions, two windows each.
    label = np.r_[np.repeat(np.arange(len(known)), 2), np.full(32, -1)]
    group = np.repeat(np.arange(len(label)), 2)
    raw = rng.normal(0, 0.2, (len(group), 2048, 10)).astype(np.float32)
    query = rng.normal(0, 0.2, (5, 2048, 10)).astype(np.float32)
    with TemporaryDirectory(prefix="p10-smoke-") as d:
        d = Path(d)
        np.savez(d / "source.npz", raw=raw, group=group, label=label)
        np.save(d / "query.npy", query)
        model_path = train_p10(
            load_source(d / "source.npz", "cs5"),
            d / "run",
            2026121201,
            torch.device("cpu"),
            smoke=True,
        )
        predict_file(model_path, d / "query.npy", d / "prediction.npz")
        model, _ = load_student(model_path)
        logits, codes = predict_windows(model, query)
        singles = [predict_windows(model, w[None])[0] for w in query]
        order = np.array([4, 2, 3, 0, 1])
        shuffled, _ = predict_windows(model, query[order])
        np.testing.assert_allclose(np.concatenate(singles), logits, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal((shuffled > 0) @ np.array(BIT_WEIGHTS), codes[order])
        assert codes.shape == (5,)
    print(
        "PASS: synthetic source training, BP targets, checkpoint and single-window inference. No benchmark score."
    )
