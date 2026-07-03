#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-level bootstrap CI for KL-grade prediction CSVs.")
    parser.add_argument("--prediction-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--n-bootstrap", default=10000, type=int)
    parser.add_argument("--seed", default=20260628, type=int)
    parser.add_argument("--num-classes", default=5, type=int)
    return parser.parse_args()


def qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    observed = np.zeros((num_classes, num_classes), dtype=np.float64)
    for a, b in zip(y_true, y_pred):
        observed[int(a), int(b)] += 1.0
    true_hist = observed.sum(axis=1)
    pred_hist = observed.sum(axis=0)
    total = float(len(y_true))
    if total <= 0:
        return float("nan")
    expected = np.outer(true_hist, pred_hist) / total
    weights = np.zeros_like(observed)
    denom = float((num_classes - 1) ** 2)
    for i in range(num_classes):
        for j in range(num_classes):
            weights[i, j] = ((i - j) ** 2) / denom
    observed_score = float((weights * observed).sum())
    expected_score = float((weights * expected).sum())
    return 1.0 - observed_score / expected_score if expected_score > 0 else 1.0


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    values: list[float] = []
    for cls in range(num_classes):
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        values.append(2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)
    return float(np.mean(values))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": macro_f1(y_true, y_pred, num_classes),
        "qwk": qwk(y_true, y_pred, num_classes),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
    }


def ci(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "ci95_low": float(np.quantile(arr, 0.025)),
        "ci95_high": float(np.quantile(arr, 0.975)),
    }


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.prediction_csv)
    missing = [col for col in ["y_true", "y_pred"] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {args.prediction_csv}")

    y_true = df["y_true"].to_numpy(dtype=np.int64)
    y_pred = df["y_pred"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    n = len(df)
    original = compute_metrics(y_true, y_pred, args.num_classes)
    samples: dict[str, list[float]] = {key: [] for key in original}
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, n, size=n)
        metrics = compute_metrics(y_true[idx], y_pred[idx], args.num_classes)
        for key, value in metrics.items():
            samples[key].append(value)

    payload = {
        "prediction_csv": str(args.prediction_csv),
        "n_samples": int(n),
        "n_bootstrap": int(args.n_bootstrap),
        "seed": int(args.seed),
        "unit": "image",
        "original_metrics": original,
        "bootstrap": {key: ci(values) for key, values in samples.items()},
        "interpretation_note": (
            "Image-level bootstrap only. It does not imply patient-level uncertainty because the target dataset "
            "does not provide authoritative patient identifiers."
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
