"""Strict source and query NPZ contracts."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np
from ..protocol import KNOWN_CODES, WINDOW_SHAPE


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_windows(raw):
    if raw.dtype != np.float32 or raw.ndim != 3 or raw.shape[1:] != WINDOW_SHAPE or len(raw) == 0:
        raise ValueError("Expected nonempty float32 raw array [N, 2048, 10].")
    for start in range(0, len(raw), 128):
        if not np.isfinite(raw[start : start + 128]).all():
            raise ValueError("Waveform data contain NaN or infinity.")


@dataclass(frozen=True)
class Source:
    raw: np.ndarray
    group: np.ndarray
    label: np.ndarray
    known_codes: tuple
    profile: str
    fingerprint: str


def load_source(path, profile):
    known = KNOWN_CODES[profile]
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"raw", "group", "label"}:
            raise ValueError("Source NPZ must contain only raw, group and label.")
        raw, group, label = data["raw"], data["group"], data["label"]
    validate_windows(raw)
    if group.dtype.kind not in "iu" or label.dtype.kind not in "iu":
        raise ValueError("Group and label must be integer arrays.")
    group = group.astype(np.int64)
    label = label.astype(np.int64)
    if group.shape != (len(raw),) or label.ndim != 1 or not len(label):
        raise ValueError("Expected group[N] and label[G].")
    if not np.all((group >= 0) & (group < len(label))):
        raise ValueError("Group IDs must be in 0..G-1.")
    counts = np.bincount(group, minlength=len(label))
    if not np.array_equal(group, np.repeat(np.arange(len(label)), counts)):
        raise ValueError("Rows must be grouped in consecutive group-ID order.")
    if counts.min() < 2:
        raise ValueError("Every group needs at least two windows for disjoint views.")
    if not np.isin(label, np.arange(-1, len(known))).all():
        raise ValueError("Only public class indices or -1 for anonymous groups are allowed.")
    if any(np.count_nonzero(label == c) < 2 for c in range(len(known))):
        raise ValueError("Every publicly labeled class needs at least two acquisition groups.")
    if np.count_nonzero(label == -1) < 32:
        raise ValueError("At least 32 anonymous groups are required by P10 sampling.")
    return Source(raw, group, label, known, profile, sha256_file(path))


def load_query(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"raw"}:
                raise ValueError("Query NPZ must contain only raw; labels are evaluation-only.")
            raw = data["raw"]
    else:
        raise ValueError("Use a query .npy or raw-only .npz file.")
    validate_windows(raw)
    return raw
