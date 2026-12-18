"""P10 command line; training, independent deployment and isolated scoring."""

import argparse
import json
from pathlib import Path
from .protocol import KNOWN_CODES
from .inputs.schema import load_source
from .training.pipeline import train_p10
from .training.runtime import as_device
from .deployment.predict import predict_file
from .evaluation.metrics import evaluate
from .validation.smoke import smoke_test


def main():
    p = argparse.ArgumentParser(
        prog="p10", description="P10 source-only training and Direct16 deployment"
    )
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train B01, R00 and A, then fixed BP and the P10 student.")
    train.add_argument("--source", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--profile", choices=KNOWN_CODES, default="cs5")
    train.add_argument("--seed", type=int, default=2026121201)
    train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    train.add_argument(
        "--parents",
        type=Path,
        help="Optional previously trained P10 parent directory, same source/profile/seed.",
    )
    pred = sub.add_parser(
        "predict", help="Predict unknown windows using the deployment-only model."
    )
    pred.add_argument("--model", type=Path, required=True)
    pred.add_argument("--query", type=Path, required=True)
    pred.add_argument("--out", type=Path, required=True)
    pred.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    pred.add_argument("--batch-size", type=int, default=128)
    score = sub.add_parser(
        "evaluate", help="Evaluate a completed independent answer with held-out truth."
    )
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--profile", choices=KNOWN_CODES, default="cs5")
    score.add_argument("--out", type=Path)
    sub.add_parser(
        "smoke", help="Run a small synthetic CPU end-to-end check without dataset files."
    )
    a = p.parse_args()
    if a.command == "train":
        path = train_p10(
            load_source(a.source, a.profile), a.out, a.seed, as_device(a.device), a.parents
        )
        print(f"Deployment checkpoint: {path}")
    elif a.command == "predict":
        if a.batch_size <= 0:
            p.error("--batch-size must be positive")
        predict_file(a.model, a.query, a.out, str(as_device(a.device)), a.batch_size)
    elif a.command == "evaluate":
        report = json.dumps(
            evaluate(a.predictions, a.truth, a.profile), ensure_ascii=False, indent=2
        )
        print(report)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(report + "\n", encoding="utf-8")
    else:
        smoke_test()
