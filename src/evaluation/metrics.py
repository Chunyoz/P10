"""Direct16 window macro and optional H1 hierarchy scoring."""

from collections import defaultdict
from statistics import mean
import numpy as np
from ..protocol import KNOWN_CODES


def evaluate(prediction, truth, profile):
    known = KNOWN_CODES[profile]
    with np.load(prediction, allow_pickle=False) as p:
        codes, uid = p["codes"], p["uid"]
    with np.load(truth, allow_pickle=False) as t:
        y = t["codes"]
        meta = {k: t[k] for k in ("recording_id", "capture_id", "severity_cell") if k in t.files}
    if (
        codes.shape != y.shape
        or y.ndim != 1
        or not np.array_equal(uid, np.arange(len(y)))
        or codes.dtype.kind not in "iu"
        or y.dtype.kind not in "iu"
        or not np.isin(codes, np.arange(16)).all()
        or not np.isin(y, np.arange(16)).all()
    ):
        raise ValueError(
            "Truth codes must be in the original prediction row order, as integers 0..15."
        )
    novel = sorted(set(y.tolist()) - set(known))
    if not novel or not set(known) <= set(y.tolist()):
        raise ValueError(
            "Evaluation requires the registered known classes and at least one novel class."
        )
    ok = codes == y
    per_class = {int(c): float(ok[y == c].mean()) for c in (*known, *novel)}

    def aggregate(values):
        return {
            "novel": 100 * mean(values[c] for c in novel),
            "known": 100 * mean(values[c] for c in known),
            "worst_known": 100 * min(values[c] for c in known),
            "per_class": {f"{c:04b}": 100 * values[c] for c in values},
        }

    result = {
        "method": "P10",
        "profile": profile,
        "windows": len(y),
        "window_macro_direct16": aggregate(per_class),
    }
    if meta:
        if len(meta) != 3 or any(v.shape != y.shape for v in meta.values()):
            raise ValueError("Supply all three row-aligned H1 metadata arrays together.")
        # Window -> recording -> capture -> severity cell -> class.
        # Composite identifiers prevent collisions across different classes or cells.
        by_recording = defaultdict(list)
        for i, v in enumerate(ok):
            key = (
                int(y[i]),
                str(meta["severity_cell"][i]),
                str(meta["capture_id"][i]),
                str(meta["recording_id"][i]),
            )
            by_recording[key].append(float(v))
        by_capture = defaultdict(list)
        for (c, cell, capture, _), values in by_recording.items():
            by_capture[c, cell, capture].append(mean(values))
        by_cell = defaultdict(list)
        for (c, cell, _), values in by_capture.items():
            by_cell[c, cell].append(mean(values))
        by_class = defaultdict(list)
        for (c, _), values in by_cell.items():
            by_class[c].append(mean(values))
        result["hierarchical_direct16"] = aggregate({c: mean(v) for c, v in by_class.items()})
    return result
