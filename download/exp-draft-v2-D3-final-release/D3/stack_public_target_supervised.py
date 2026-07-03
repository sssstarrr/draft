#!/data/home/panxing/miniconda3/envs/sota/bin/python
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


META_COLS = ["patient_id", "image_path", "side", "y_true"]
PROB_COLS = [f"prob_KL{i}" for i in range(5)]
ORDINAL_LOGIT_COLS = [f"ordinal_logit_{i}" for i in range(4)]


@dataclass
class CandidateSplit:
    name: str
    train_csv: Path
    val_csv: Path
    test_csv: Path


@dataclass
class SplitBundle:
    meta: pd.DataFrame
    probs_by_name: dict[str, np.ndarray]
    ordinal_logits_by_name: dict[str, np.ndarray]
    y_true: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised stacking on D3 public target train/val/test splits.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Format: name=train_csv::val_csv::test_csv . Repeat this flag for each candidate.",
    )
    parser.add_argument("--rank-objective", type=str, default="qwk_lex", choices=["qwk_lex", "goal_gap"])
    parser.add_argument("--target-qwk", type=float, default=0.85)
    parser.add_argument("--target-accuracy", type=float, default=0.65)
    parser.add_argument("--target-macro-f1", type=float, default=0.65)
    parser.add_argument(
        "--feature-mode",
        type=str,
        default="probs_only",
        choices=["probs_only", "with_ordinal_logits"],
        help="Whether to augment stacking features with ordinal logits and derived cumulative probabilities.",
    )
    return parser.parse_args()


def parse_candidates(values: list[str]) -> list[CandidateSplit]:
    items: list[CandidateSplit] = []
    for item in values:
        if "=" not in item or "::" not in item:
            raise ValueError(f"Invalid candidate spec: {item}")
        name, payload = item.split("=", 1)
        train_csv, val_csv, test_csv = payload.split("::", 2)
        items.append(
            CandidateSplit(
                name=name.strip(),
                train_csv=Path(train_csv.strip()).expanduser().resolve(),
                val_csv=Path(val_csv.strip()).expanduser().resolve(),
                test_csv=Path(test_csv.strip()).expanduser().resolve(),
            )
        )
    if not items:
        raise ValueError("At least one --candidate is required.")
    return items


def _load_probs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [col for col in META_COLS[:3] + ["y_true"] + PROB_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    return df


def _align_frames(frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    anchor = frames[0][META_COLS].copy()
    out = [frames[0].reset_index(drop=True)]
    for df in frames[1:]:
        merged = anchor.merge(
            df,
            on=META_COLS,
            how="left",
            sort=False,
            validate="one_to_one",
            suffixes=("", "_dup"),
        )
        if len(merged) != len(anchor):
            raise ValueError("Frame alignment changed row count.")
        out.append(merged[df.columns].reset_index(drop=True))
    return out


def _load_split(candidates: list[CandidateSplit], split_name: str) -> SplitBundle:
    csv_paths = [getattr(item, f"{split_name}_csv") for item in candidates]
    frames = _align_frames([_load_probs(path) for path in csv_paths])
    meta = frames[0][META_COLS].copy().reset_index(drop=True)
    probs_by_name = {
        item.name: frame[PROB_COLS].to_numpy(dtype=np.float32)
        for item, frame in zip(candidates, frames)
    }
    ordinal_logits_by_name: dict[str, np.ndarray] = {}
    for item, frame in zip(candidates, frames):
        if all(col in frame.columns for col in ORDINAL_LOGIT_COLS):
            ordinal_logits_by_name[item.name] = frame[ORDINAL_LOGIT_COLS].to_numpy(dtype=np.float32)
    y_true = meta["y_true"].to_numpy(dtype=np.int64)
    return SplitBundle(
        meta=meta,
        probs_by_name=probs_by_name,
        ordinal_logits_by_name=ordinal_logits_by_name,
        y_true=y_true,
    )


def _safe_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    probs = np.clip(probs, 1.0e-8, 1.0)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), 1.0e-8, None)


def _entropy(probs: np.ndarray) -> np.ndarray:
    probs = _safe_probs(probs)
    return -(probs * np.log(probs)).sum(axis=1, keepdims=True)


def _ordinal_probs_from_logits(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    ge_probs = 1.0 / (1.0 + np.exp(-logits))
    class_probs = np.zeros((logits.shape[0], 5), dtype=np.float32)
    class_probs[:, 0] = 1.0 - ge_probs[:, 0]
    class_probs[:, 1] = ge_probs[:, 0] - ge_probs[:, 1]
    class_probs[:, 2] = ge_probs[:, 1] - ge_probs[:, 2]
    class_probs[:, 3] = ge_probs[:, 2] - ge_probs[:, 3]
    class_probs[:, 4] = ge_probs[:, 3]
    return _safe_probs(class_probs)


def _default_ordinal_logits_from_probs(probs: np.ndarray) -> np.ndarray:
    probs = _safe_probs(probs)
    ge_probs = np.stack(
        [
            probs[:, 1:].sum(axis=1),
            probs[:, 2:].sum(axis=1),
            probs[:, 3:].sum(axis=1),
            probs[:, 4:].sum(axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    ge_probs = np.clip(ge_probs, 1.0e-5, 1.0 - 1.0e-5)
    return np.log(ge_probs / (1.0 - ge_probs)).astype(np.float32)


def _extract_features(bundle: SplitBundle, candidate_names: list[str], feature_mode: str = "probs_only") -> np.ndarray:
    probs_list = [_safe_probs(bundle.probs_by_name[name]) for name in candidate_names]
    expected_list = []
    confidence_list = []
    entropy_list = []
    margin_list = []
    top1_idx_list = []
    ordinal_logits_list = []
    ordinal_probs_list = []
    ordinal_expected_list = []
    ordinal_margin_list = []
    for probs in probs_list:
        expected = (probs * np.arange(5, dtype=np.float32).reshape(1, -1)).sum(axis=1, keepdims=True)
        sorted_probs = np.sort(probs, axis=1)
        margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).reshape(-1, 1)
        expected_list.append(expected)
        confidence_list.append(probs.max(axis=1, keepdims=True))
        entropy_list.append(_entropy(probs))
        margin_list.append(margin)
        top1_idx_list.append(probs.argmax(axis=1, keepdims=True).astype(np.float32))

    if str(feature_mode) == "with_ordinal_logits":
        for name, probs in zip(candidate_names, probs_list):
            logits = bundle.ordinal_logits_by_name.get(name)
            if logits is None:
                logits = _default_ordinal_logits_from_probs(probs)
            ord_probs = _ordinal_probs_from_logits(logits)
            ord_expected = (ord_probs * np.arange(5, dtype=np.float32).reshape(1, -1)).sum(axis=1, keepdims=True)
            ord_sorted = np.sort(ord_probs, axis=1)
            ord_margin = (ord_sorted[:, -1] - ord_sorted[:, -2]).reshape(-1, 1)
            ordinal_logits_list.append(logits.astype(np.float32))
            ordinal_probs_list.append(ord_probs.astype(np.float32))
            ordinal_expected_list.append(ord_expected.astype(np.float32))
            ordinal_margin_list.append(ord_margin.astype(np.float32))

    mean_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
    std_probs = np.std(np.stack(probs_list, axis=0), axis=0)
    mean_expected = np.mean(np.concatenate(expected_list, axis=1), axis=1, keepdims=True)
    std_expected = np.std(np.concatenate(expected_list, axis=1), axis=1, keepdims=True)
    disagreement = np.mean(
        np.stack([np.abs(probs - mean_probs).sum(axis=1, keepdims=True) for probs in probs_list], axis=0),
        axis=0,
    )

    features = [
        np.concatenate(probs_list, axis=1),
        np.concatenate(expected_list, axis=1),
        np.concatenate(confidence_list, axis=1),
        np.concatenate(entropy_list, axis=1),
        np.concatenate(margin_list, axis=1),
        np.concatenate(top1_idx_list, axis=1),
        mean_probs,
        std_probs,
        mean_expected,
        std_expected,
        disagreement,
    ]
    if ordinal_logits_list:
        features.extend(
            [
                np.concatenate(ordinal_logits_list, axis=1),
                np.concatenate(ordinal_probs_list, axis=1),
                np.concatenate(ordinal_expected_list, axis=1),
                np.concatenate(ordinal_margin_list, axis=1),
            ]
        )
    return np.concatenate(features, axis=1).astype(np.float32)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def _goal_gap(metrics: dict[str, float], target_qwk: float, target_accuracy: float, target_macro_f1: float) -> float:
    return math.sqrt(
        max(0.0, float(target_qwk) - float(metrics["qwk"])) ** 2
        + max(0.0, float(target_accuracy) - float(metrics["accuracy"])) ** 2
        + max(0.0, float(target_macro_f1) - float(metrics["macro_f1"])) ** 2
    )


def _metrics_rank_key(
    metrics: dict[str, float],
    rank_objective: str = "qwk_lex",
    target_qwk: float = 0.85,
    target_accuracy: float = 0.65,
    target_macro_f1: float = 0.65,
) -> tuple[float, float, float, float]:
    if str(rank_objective) == "goal_gap":
        gap = _goal_gap(
            metrics,
            target_qwk=float(target_qwk),
            target_accuracy=float(target_accuracy),
            target_macro_f1=float(target_macro_f1),
        )
        return (-float(gap), float(metrics["qwk"]), float(metrics["macro_f1"]), float(metrics["accuracy"]))
    return (float(metrics["qwk"]), float(metrics["macro_f1"]), float(metrics["accuracy"]), -float(metrics["mae"]))


def _rank_key(
    row: dict,
    rank_objective: str = "qwk_lex",
    target_qwk: float = 0.85,
    target_accuracy: float = 0.65,
    target_macro_f1: float = 0.65,
) -> tuple[float, float, float, float]:
    return _metrics_rank_key(
        row["val_metrics"],
        rank_objective=rank_objective,
        target_qwk=target_qwk,
        target_accuracy=target_accuracy,
        target_macro_f1=target_macro_f1,
    )


def _threshold_score(values: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    cuts = np.maximum.accumulate(cutpoints.astype(np.float32))
    return np.clip(np.digitize(values.astype(np.float32), bins=cuts, right=False), 0, 4).astype(np.int64)


def _tune_score_cutpoints(
    values: np.ndarray,
    y_true: np.ndarray,
    grid: np.ndarray | None = None,
    passes: int = 4,
    rank_objective: str = "qwk_lex",
    target_qwk: float = 0.85,
    target_accuracy: float = 0.65,
    target_macro_f1: float = 0.65,
) -> list[float]:
    if grid is None:
        grid = np.linspace(0.30, 3.70, 69, dtype=np.float32)
    cutpoints = np.array([0.50, 1.50, 2.50, 3.50], dtype=np.float32)

    def score(cuts: np.ndarray) -> tuple[float, float, float, float]:
        pred = _threshold_score(values, cuts)
        metrics = _compute_metrics(y_true, pred)
        return _metrics_rank_key(
            metrics,
            rank_objective=rank_objective,
            target_qwk=target_qwk,
            target_accuracy=target_accuracy,
            target_macro_f1=target_macro_f1,
        )

    best = score(cutpoints)
    for _ in range(int(passes)):
        improved = False
        for idx in range(4):
            local_best = best
            local_cut = cutpoints[idx]
            for value in grid:
                trial = cutpoints.copy()
                trial[idx] = value
                trial = np.maximum.accumulate(trial)
                trial_score = score(trial)
                if trial_score > local_best:
                    local_best = trial_score
                    local_cut = value
            if local_best > best:
                cutpoints[idx] = local_cut
                cutpoints = np.maximum.accumulate(cutpoints)
                best = local_best
                improved = True
        if not improved:
            break
    return [float(x) for x in np.maximum.accumulate(cutpoints)]


def _save_prediction_csv(path: Path, meta: pd.DataFrame, y_pred: np.ndarray, probs: np.ndarray) -> None:
    probs = _safe_probs(probs)
    out = meta.copy()
    out["y_pred"] = y_pred.astype(np.int64)
    out["expected_kl"] = (probs * np.arange(5, dtype=np.float32).reshape(1, -1)).sum(axis=1).astype(np.float32)
    out["kl_ge2_prob"] = probs[:, 2:].sum(axis=1).astype(np.float32)
    for idx in range(5):
        out[f"prob_KL{idx}"] = probs[:, idx].astype(np.float32)
    out.to_csv(path, index=False)


def _fit_classifier(
    estimator,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    test_x: np.ndarray,
) -> dict[str, np.ndarray]:
    estimator.fit(train_x, train_y)
    if hasattr(estimator, "predict_proba"):
        train_probs = estimator.predict_proba(train_x)
        val_probs = estimator.predict_proba(val_x)
        test_probs = estimator.predict_proba(test_x)
    else:
        raise ValueError("Classifier estimator must implement predict_proba")
    train_probs = _safe_probs(train_probs)
    val_probs = _safe_probs(val_probs)
    test_probs = _safe_probs(test_probs)
    return {"train_probs": train_probs, "val_probs": val_probs, "test_probs": test_probs}


def _fit_regressor(
    estimator,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    test_x: np.ndarray,
) -> dict[str, np.ndarray]:
    estimator.fit(train_x, train_y.astype(np.float32))
    train_score = np.clip(estimator.predict(train_x).astype(np.float32), 0.0, 4.0)
    val_score = np.clip(estimator.predict(val_x).astype(np.float32), 0.0, 4.0)
    test_score = np.clip(estimator.predict(test_x).astype(np.float32), 0.0, 4.0)
    return {"train_score": train_score, "val_score": val_score, "test_score": test_score}


def _score_probs(y_true: np.ndarray, probs: np.ndarray, mode: str, cutpoints: list[float] | None = None) -> tuple[np.ndarray, dict[str, float]]:
    probs = _safe_probs(probs)
    if mode == "argmax":
        pred = probs.argmax(axis=1).astype(np.int64)
    elif mode == "expected_cut":
        score = (probs * np.arange(5, dtype=np.float32).reshape(1, -1)).sum(axis=1)
        pred = _threshold_score(score, np.asarray(cutpoints, dtype=np.float32))
    else:
        raise ValueError(f"Unknown probability scoring mode: {mode}")
    return pred, _compute_metrics(y_true, pred)


def _score_regression(y_true: np.ndarray, score: np.ndarray, cutpoints: list[float]) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    pred = _threshold_score(score, np.asarray(cutpoints, dtype=np.float32))
    bins = np.asarray([0.0] + list(cutpoints) + [4.01], dtype=np.float32)
    probs = np.zeros((len(score), 5), dtype=np.float32)
    for idx in range(5):
        mask = (score >= bins[idx]) & (score < bins[idx + 1])
        probs[mask, idx] = 1.0
    probs = _safe_probs(probs)
    return pred, probs, _compute_metrics(y_true, pred)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_kwargs = {
        "rank_objective": str(args.rank_objective),
        "target_qwk": float(args.target_qwk),
        "target_accuracy": float(args.target_accuracy),
        "target_macro_f1": float(args.target_macro_f1),
    }

    candidates = parse_candidates(args.candidate)
    candidate_names = [item.name for item in candidates]

    train_bundle = _load_split(candidates, "train")
    val_bundle = _load_split(candidates, "val")
    test_bundle = _load_split(candidates, "test")

    train_x = _extract_features(train_bundle, candidate_names, feature_mode=str(args.feature_mode))
    val_x = _extract_features(val_bundle, candidate_names, feature_mode=str(args.feature_mode))
    test_x = _extract_features(test_bundle, candidate_names, feature_mode=str(args.feature_mode))
    train_y = train_bundle.y_true
    val_y = val_bundle.y_true
    test_y = test_bundle.y_true

    runs: list[dict] = []

    classifier_specs: list[tuple[str, Callable[[], object]]] = [
        (
            "logreg_c0.25_bal",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.25,
                    solver="lbfgs",
                    multi_class="multinomial",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ),
        (
            "logreg_c0.5_bal",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=0.5,
                    solver="lbfgs",
                    multi_class="multinomial",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ),
        (
            "logreg_c1.0_bal",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    multi_class="multinomial",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ),
        (
            "logreg_c2.0_none",
            lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=2.0,
                    solver="lbfgs",
                    multi_class="multinomial",
                    class_weight=None,
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ),
        (
            "hgb_cls_d3_lr005_leaf20",
            lambda: HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=3,
                max_leaf_nodes=20,
                min_samples_leaf=20,
                l2_regularization=0.1,
                max_iter=300,
                random_state=42,
            ),
        ),
        (
            "hgb_cls_d4_lr005_leaf31",
            lambda: HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=4,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=0.05,
                max_iter=300,
                random_state=42,
            ),
        ),
        (
            "et_cls_400_bal",
            lambda: ExtraTreesClassifier(
                n_estimators=400,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "rf_cls_400_bal",
            lambda: RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]

    regression_specs: list[tuple[str, Callable[[], object]]] = [
        (
            "ridge_a1.0",
            lambda: make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0, random_state=42),
            ),
        ),
        (
            "ridge_a4.0",
            lambda: make_pipeline(
                StandardScaler(),
                Ridge(alpha=4.0, random_state=42),
            ),
        ),
        (
            "hgb_reg_d3_lr005_leaf20",
            lambda: HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=3,
                max_leaf_nodes=20,
                min_samples_leaf=20,
                l2_regularization=0.1,
                max_iter=300,
                random_state=42,
            ),
        ),
        (
            "hgb_reg_d4_lr005_leaf31",
            lambda: HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_depth=4,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=0.05,
                max_iter=300,
                random_state=42,
            ),
        ),
    ]

    for name, factory in classifier_specs:
        estimator = factory()
        outputs = _fit_classifier(estimator, train_x, train_y, val_x, test_x)
        train_probs = outputs["train_probs"]
        val_probs = outputs["val_probs"]
        test_probs = outputs["test_probs"]

        argmax_train_pred, _ = _score_probs(train_y, train_probs, mode="argmax")
        argmax_val_pred, argmax_val_metrics = _score_probs(val_y, val_probs, mode="argmax")
        argmax_test_pred, argmax_test_metrics = _score_probs(test_y, test_probs, mode="argmax")
        runs.append(
            {
                "model_name": name,
                "family": "classifier",
                "decode_mode": "argmax",
                "cutpoints": None,
                "val_metrics": argmax_val_metrics,
                "test_metrics": argmax_test_metrics,
                "train_pred": argmax_train_pred,
                "val_pred": argmax_val_pred,
                "test_pred": argmax_test_pred,
                "train_probs": train_probs,
                "val_probs": val_probs,
                "test_probs": test_probs,
            }
        )

        val_expected = (val_probs * np.arange(5, dtype=np.float32).reshape(1, -1)).sum(axis=1)
        cutpoints = _tune_score_cutpoints(
            val_expected,
            val_y,
            rank_objective=str(args.rank_objective),
            target_qwk=float(args.target_qwk),
            target_accuracy=float(args.target_accuracy),
            target_macro_f1=float(args.target_macro_f1),
        )
        cut_train_pred, _ = _score_probs(train_y, train_probs, mode="expected_cut", cutpoints=cutpoints)
        cut_val_pred, cut_val_metrics = _score_probs(val_y, val_probs, mode="expected_cut", cutpoints=cutpoints)
        cut_test_pred, cut_test_metrics = _score_probs(test_y, test_probs, mode="expected_cut", cutpoints=cutpoints)
        runs.append(
            {
                "model_name": name,
                "family": "classifier",
                "decode_mode": "expected_cut",
                "cutpoints": cutpoints,
                "val_metrics": cut_val_metrics,
                "test_metrics": cut_test_metrics,
                "train_pred": cut_train_pred,
                "val_pred": cut_val_pred,
                "test_pred": cut_test_pred,
                "train_probs": train_probs,
                "val_probs": val_probs,
                "test_probs": test_probs,
            }
        )

    for name, factory in regression_specs:
        estimator = factory()
        outputs = _fit_regressor(estimator, train_x, train_y, val_x, test_x)
        train_score = outputs["train_score"]
        cutpoints = _tune_score_cutpoints(
            outputs["val_score"],
            val_y,
            rank_objective=str(args.rank_objective),
            target_qwk=float(args.target_qwk),
            target_accuracy=float(args.target_accuracy),
            target_macro_f1=float(args.target_macro_f1),
        )
        train_pred, train_probs, _ = _score_regression(train_y, train_score, cutpoints)
        val_pred, val_probs, val_metrics = _score_regression(val_y, outputs["val_score"], cutpoints)
        test_pred, test_probs, test_metrics = _score_regression(test_y, outputs["test_score"], cutpoints)
        runs.append(
            {
                "model_name": name,
                "family": "regressor",
                "decode_mode": "score_cut",
                "cutpoints": cutpoints,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "train_pred": train_pred,
                "val_pred": val_pred,
                "test_pred": test_pred,
                "train_probs": train_probs,
                "val_probs": val_probs,
                "test_probs": test_probs,
            }
        )

    runs.sort(key=lambda row: _rank_key(row, **rank_kwargs), reverse=True)
    best = runs[0]

    summary = {
        "candidates": [
            {
                "name": item.name,
                "train_csv": str(item.train_csv),
                "val_csv": str(item.val_csv),
                "test_csv": str(item.test_csv),
            }
            for item in candidates
        ],
        "feature_mode": str(args.feature_mode),
        "feature_dim": int(train_x.shape[1]),
        "num_train": int(len(train_y)),
        "num_val": int(len(val_y)),
        "num_test": int(len(test_y)),
        "rank_objective": str(args.rank_objective),
        "target_qwk": float(args.target_qwk),
        "target_accuracy": float(args.target_accuracy),
        "target_macro_f1": float(args.target_macro_f1),
        "top_rows": [
            {
                "rank": rank,
                "model_name": row["model_name"],
                "family": row["family"],
                "decode_mode": row["decode_mode"],
                "cutpoints": row["cutpoints"],
                "goal_gap": _goal_gap(row["val_metrics"], float(args.target_qwk), float(args.target_accuracy), float(args.target_macro_f1)),
                "val_metrics": row["val_metrics"],
                "test_metrics": row["test_metrics"],
            }
            for rank, row in enumerate(runs[:20], start=1)
        ],
        "best_by_val_qwk": {
            "model_name": best["model_name"],
            "family": best["family"],
            "decode_mode": best["decode_mode"],
            "cutpoints": best["cutpoints"],
            "goal_gap": _goal_gap(best["val_metrics"], float(args.target_qwk), float(args.target_accuracy), float(args.target_macro_f1)),
            "val_metrics": best["val_metrics"],
            "test_metrics": best["test_metrics"],
        },
    }
    (output_dir / "stacking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with (output_dir / "stacking_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "model_name",
                "family",
                "decode_mode",
                "cutpoints",
                "goal_gap",
                "val_qwk",
                "val_acc",
                "val_macro_f1",
                "val_mae",
                "test_qwk",
                "test_acc",
                "test_macro_f1",
                "test_mae",
            ]
        )
        for rank, row in enumerate(runs, start=1):
            writer.writerow(
                [
                    rank,
                    row["model_name"],
                    row["family"],
                    row["decode_mode"],
                    json.dumps(row["cutpoints"], ensure_ascii=False) if row["cutpoints"] is not None else "",
                    _goal_gap(row["val_metrics"], float(args.target_qwk), float(args.target_accuracy), float(args.target_macro_f1)),
                    row["val_metrics"]["qwk"],
                    row["val_metrics"]["accuracy"],
                    row["val_metrics"]["macro_f1"],
                    row["val_metrics"]["mae"],
                    row["test_metrics"]["qwk"],
                    row["test_metrics"]["accuracy"],
                    row["test_metrics"]["macro_f1"],
                    row["test_metrics"]["mae"],
                ]
            )

    _save_prediction_csv(output_dir / "best_target_train_predictions.csv", train_bundle.meta, best["train_pred"], best["train_probs"])
    _save_prediction_csv(output_dir / "best_target_val_predictions.csv", val_bundle.meta, best["val_pred"], best["val_probs"])
    _save_prediction_csv(output_dir / "best_target_test_predictions.csv", test_bundle.meta, best["test_pred"], best["test_probs"])
    (output_dir / "best_target_val_metrics.json").write_text(json.dumps(best["val_metrics"], indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "best_target_test_metrics.json").write_text(json.dumps(best["test_metrics"], indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "best_model_name": best["model_name"],
                "best_family": best["family"],
                "best_decode_mode": best["decode_mode"],
                "best_cutpoints": best["cutpoints"],
                "best_goal_gap": _goal_gap(best["val_metrics"], float(args.target_qwk), float(args.target_accuracy), float(args.target_macro_f1)),
                "val_metrics": best["val_metrics"],
                "test_metrics": best["test_metrics"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
