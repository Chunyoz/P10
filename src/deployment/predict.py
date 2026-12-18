"""P10 portable checkpoint and independent-window prediction."""

from pathlib import Path
import numpy as np
import torch
from ..protocol import BIT_WEIGHTS
from ..inputs.schema import load_query, validate_windows
from ..models.student import P10Student
from ..features.spectra import r00_features


def load_student(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    if meta.get("method") != "P10":
        raise ValueError("Expected a P10 deployment checkpoint.")
    model = P10Student()
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), meta


@torch.inference_mode()
def predict_windows(model, raw, batch=128):
    validate_windows(raw)
    device = next(model.parameters()).device
    logits = []
    for i in range(0, len(raw), batch):
        feature = r00_features(raw[i : i + batch]).to(device)
        logits.append(model(feature).cpu().numpy())
    logits = np.concatenate(logits)
    if not np.isfinite(logits).all():
        raise ArithmeticError("Nonfinite P10 inference logits.")
    codes = (logits > 0) @ np.asarray(BIT_WEIGHTS)
    return logits, codes


def predict_file(model_path, query_path, output, device="cpu", batch=128):
    model, _ = load_student(model_path, device)
    raw = load_query(query_path)
    logits, codes = predict_windows(model, raw, batch)
    output = Path(output)
    if output.suffix.lower() != ".npz":
        raise ValueError("Prediction output must be an .npz file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".part.npz")
    np.savez_compressed(tmp, uid=np.arange(len(raw)), logits=logits, codes=codes)
    tmp.replace(output)
    print(f"Predicted {len(raw)} windows: {output}", flush=True)
