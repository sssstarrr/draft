#!/data/home/panxing/miniconda3/envs/sota/bin/python
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from stack_public_target_supervised import (
    META_COLS,
    PROB_COLS,
    _align_frames,
    _compute_metrics,
    _goal_gap,
    _load_probs,
    _save_prediction_csv,
    _safe_probs,
)


@dataclass(frozen=True)
class CandidateSplit:
    name: str
    train_csv: Path
    val_csv: Path
    test_csv: Path


@dataclass(frozen=True)
class Rule:
    name: str
    candidate_name: str
    pair_from: int
    pair_to: int
    feature_name: str
    op: str
    threshold: float
    val_switch_count: int
    train_switch_count: int
    val_metrics: dict[str, float]


@dataclass
class SplitPrediction:
    meta: pd.DataFrame
    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray
    expected: np.ndarray
    conf: np.ndarray
    margin: np.ndarray


@dataclass
class RuleSetResult:
    rule_names: list[str]
    rules: list[Rule]
    train_metrics: dict[str, float]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_switch_count: int
    val_switch_count: int
    test_switch_count: int
    train_probs: np.ndarray
    val_probs: np.ndarray
    test_probs: np.ndarray
    train_pred: np.ndarray
    val_pred: np.ndarray
    test_pred: np.ndarray
    train_rule_names: list[str]
    val_rule_names: list[str]
    test_rule_names: list[str]
    train_sources: list[str]
    val_sources: list[str]
    test_sources: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rule-based routing search on D3 public-target prediction CSVs.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--default-candidate",
        type=str,
        required=True,
        help="Format: name=train_csv::val_csv::test_csv",
    )
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Format: name=train_csv::val_csv::test_csv . Repeat for alternative candidates.",
    )
    parser.add_argument("--max-rules", type=int, default=3)
    parser.add_argument("--candidate-rule-pool", type=int, default=24)
    parser.add_argument("--max-thresholds-per-feature", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-class-diff", type=int, default=1)
    parser.add_argument("--target-qwk", type=float, default=0.85)
    parser.add_argument("--target-accuracy", type=float, default=0.70)
    parser.add_argument("--target-macro-f1", type=float, default=0.70)
    return parser.parse_args()


def parse_candidate(item: str) -> CandidateSplit:
    if "=" not in item or "::" not in item:
        raise ValueError(f"Invalid candidate spec: {item}")
    name, payload = item.split("=", 1)
    train_csv, val_csv, test_csv = payload.split("::", 2)
    return CandidateSplit(
        name=name.strip(),
        train_csv=Path(train_csv.strip()).expanduser().resolve(),
        val_csv=Path(val_csv.strip()).expanduser().resolve(),
        test_csv=Path(test_csv.strip()).expanduser().resolve(),
    )


def load_split(path: Path) -> pd.DataFrame:
    df = _load_probs(path).copy()
    if "y_pred" not in df.columns:
        raise ValueError(f"Missing y_pred in {path}")
    return df


def align_to_anchor(anchor: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    frames = _align_frames([anchor, other])
    return frames[1].reset_index(drop=True)


def build_split_prediction(df: pd.DataFrame) -> SplitPrediction:
    probs = _safe_probs(df[PROB_COLS].to_numpy(dtype=np.float32))
    expected = df["expected_kl"].to_numpy(dtype=np.float32) if "expected_kl" in df.columns else (
        probs * np.arange(5, dtype=np.float32).reshape(1, -1)
    ).sum(axis=1).astype(np.float32)
    sorted_probs = np.sort(probs, axis=1)
    margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).astype(np.float32)
    return SplitPrediction(
        meta=df[META_COLS].copy().reset_index(drop=True),
        y_true=df["y_true"].to_numpy(dtype=np.int64),
        y_pred=df["y_pred"].to_numpy(dtype=np.int64),
        probs=probs,
        expected=expected,
        conf=probs.max(axis=1).astype(np.float32),
        margin=margin,
    )


def load_candidate_bundle(candidate: CandidateSplit, anchors: dict[str, pd.DataFrame] | None = None) -> dict[str, SplitPrediction]:
    raw = {
        "train": load_split(candidate.train_csv),
        "val": load_split(candidate.val_csv),
        "test": load_split(candidate.test_csv),
    }
    if anchors is None:
        aligned = raw
    else:
        aligned = {split: align_to_anchor(anchors[split], df) for split, df in raw.items()}
    return {split: build_split_prediction(df) for split, df in aligned.items()}


def threshold_candidates(values: np.ndarray, max_thresholds_per_feature: int) -> list[float]:
    values = np.unique(np.round(values.astype(np.float64), 6))
    if len(values) <= max_thresholds_per_feature:
        return [float(x) for x in values.tolist()]
    quantiles = np.linspace(0.0, 1.0, max_thresholds_per_feature, dtype=np.float64)
    sampled = np.unique(np.round(np.quantile(values, quantiles), 6))
    return [float(x) for x in sampled.tolist()]


def metrics_rank_key(
    metrics: dict[str, float],
    *,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> tuple[float, float, float, float]:
    gap = _goal_gap(
        metrics,
        target_qwk=float(target_qwk),
        target_accuracy=float(target_accuracy),
        target_macro_f1=float(target_macro_f1),
    )
    return (
        -float(gap),
        float(metrics["accuracy"]),
        float(metrics["qwk"]),
        float(metrics["macro_f1"]),
    )


def rule_rank_key(
    rule: Rule,
    *,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> tuple[float, float, float, float, int, int]:
    metrics = rule.val_metrics
    gap = _goal_gap(
        metrics,
        target_qwk=float(target_qwk),
        target_accuracy=float(target_accuracy),
        target_macro_f1=float(target_macro_f1),
    )
    return (
        -float(gap),
        int(rule.train_switch_count),
        float(metrics["accuracy"]),
        float(metrics["qwk"]),
        float(metrics["macro_f1"]),
        -int(rule.val_switch_count),
    )


def build_rule_name(candidate_name: str, pair_from: int, pair_to: int, feature_name: str, op: str, threshold: float) -> str:
    op_token = "le" if op == "<=" else "ge"
    threshold_token = f"{threshold:.6f}".rstrip("0").rstrip(".").replace(".", "p").replace("-", "m")
    return f"{candidate_name}__{pair_from}to{pair_to}__{feature_name}_{op_token}_{threshold_token}"


def evaluate_single_rule(
    default_split: SplitPrediction,
    candidate_split: SplitPrediction,
    *,
    pair_from: int,
    pair_to: int,
    feature_name: str,
    op: str,
    threshold: float,
) -> tuple[np.ndarray, dict[str, float]]:
    pred = default_split.y_pred.copy()
    mask = build_rule_mask(
        current_pred=pred,
        default_split=default_split,
        candidate_split=candidate_split,
        pair_from=pair_from,
        pair_to=pair_to,
        feature_name=feature_name,
        op=op,
        threshold=threshold,
    )
    pred[mask] = int(pair_to)
    return pred, _compute_metrics(default_split.y_true, pred)


def build_rule_mask(
    *,
    current_pred: np.ndarray,
    default_split: SplitPrediction,
    candidate_split: SplitPrediction,
    pair_from: int,
    pair_to: int,
    feature_name: str,
    op: str,
    threshold: float,
) -> np.ndarray:
    arrays = {
        "ref_conf": default_split.conf,
        "ref_margin": default_split.margin,
        "ref_expected": default_split.expected,
        "alt_conf": candidate_split.conf,
        "alt_margin": candidate_split.margin,
        "alt_expected": candidate_split.expected,
    }
    arr = arrays[feature_name]
    mask = (current_pred == int(pair_from)) & (candidate_split.y_pred == int(pair_to))
    if op == "<=":
        mask &= arr <= (float(threshold) + 1.0e-9)
    elif op == ">=":
        mask &= arr >= (float(threshold) - 1.0e-9)
    else:
        raise ValueError(f"Unsupported op: {op}")
    return mask


def deduplicate_rules(
    rules: list[Rule],
    *,
    default_val: SplitPrediction,
    candidate_val_splits: dict[str, SplitPrediction],
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> list[Rule]:
    best_by_key: dict[tuple[str, int, int, tuple[int, ...]], Rule] = {}
    for rule in rules:
        mask = build_rule_mask(
            current_pred=default_val.y_pred.copy(),
            default_split=default_val,
            candidate_split=candidate_val_splits[rule.candidate_name],
            pair_from=rule.pair_from,
            pair_to=rule.pair_to,
            feature_name=rule.feature_name,
            op=rule.op,
            threshold=rule.threshold,
        )
        key = (
            rule.candidate_name,
            int(rule.pair_from),
            int(rule.pair_to),
            tuple(np.nonzero(mask)[0].tolist()),
        )
        old = best_by_key.get(key)
        if old is None or rule_rank_key(
            rule,
            target_qwk=target_qwk,
            target_accuracy=target_accuracy,
            target_macro_f1=target_macro_f1,
        ) > rule_rank_key(
            old,
            target_qwk=target_qwk,
            target_accuracy=target_accuracy,
            target_macro_f1=target_macro_f1,
        ):
            best_by_key[key] = rule
    return list(best_by_key.values())


def apply_ruleset(
    *,
    default_split: SplitPrediction,
    candidate_splits: dict[str, SplitPrediction],
    default_name: str,
    rules: list[Rule],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], int]:
    pred = default_split.y_pred.copy()
    probs = default_split.probs.copy()
    source = [default_name for _ in range(len(pred))]
    rule_names = ["" for _ in range(len(pred))]
    total_switch = 0
    for rule in rules:
        candidate_split = candidate_splits[rule.candidate_name]
        mask = build_rule_mask(
            current_pred=pred,
            default_split=default_split,
            candidate_split=candidate_split,
            pair_from=rule.pair_from,
            pair_to=rule.pair_to,
            feature_name=rule.feature_name,
            op=rule.op,
            threshold=rule.threshold,
        )
        if not np.any(mask):
            continue
        pred[mask] = int(rule.pair_to)
        probs[mask] = candidate_split.probs[mask]
        indices = np.nonzero(mask)[0].tolist()
        for idx in indices:
            source[idx] = rule.candidate_name
            rule_names[idx] = rule.name
        total_switch += len(indices)
    return pred, probs, source, rule_names, int(total_switch)


def serialize_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: float(value) for key, value in metrics.items()}


def serialize_rule(rule: Rule) -> dict[str, object]:
    data = asdict(rule)
    data["threshold"] = float(rule.threshold)
    data["pair_from"] = int(rule.pair_from)
    data["pair_to"] = int(rule.pair_to)
    data["val_switch_count"] = int(rule.val_switch_count)
    data["train_switch_count"] = int(rule.train_switch_count)
    data["val_metrics"] = serialize_metrics(rule.val_metrics)
    return data


def save_metrics(path: Path, metrics: dict[str, float]) -> None:
    path.write_text(json.dumps(serialize_metrics(metrics), indent=2, ensure_ascii=False), encoding="utf-8")


def save_switch_audit(
    path: Path,
    *,
    split: SplitPrediction,
    base_pred: np.ndarray,
    final_pred: np.ndarray,
    source_names: list[str],
    rule_names: list[str],
) -> None:
    mask = final_pred != base_pred
    rows = []
    for idx in np.nonzero(mask)[0].tolist():
        rows.append(
            {
                "patient_id": split.meta.iloc[idx]["patient_id"],
                "image_path": split.meta.iloc[idx]["image_path"],
                "side": split.meta.iloc[idx]["side"],
                "y_true": int(split.y_true[idx]),
                "base_pred": int(base_pred[idx]),
                "final_pred": int(final_pred[idx]),
                "rule_name": rule_names[idx],
                "prob_source": source_names[idx],
                "base_expected_kl": float(split.expected[idx]),
                "base_conf": float(split.conf[idx]),
                "base_margin": float(split.margin[idx]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def build_rules(
    *,
    default_bundle: dict[str, SplitPrediction],
    candidate_bundles: dict[str, dict[str, SplitPrediction]],
    max_thresholds_per_feature: int,
    max_class_diff: int,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> list[Rule]:
    default_val = default_bundle["val"]
    rules: list[Rule] = []
    feature_names = ["ref_conf", "ref_margin", "ref_expected", "alt_conf", "alt_margin", "alt_expected"]
    for candidate_name, bundle in candidate_bundles.items():
        val_split = bundle["val"]
        train_split = bundle["train"]
        for pair_from, pair_to in sorted(set(zip(default_val.y_pred.tolist(), val_split.y_pred.tolist()))):
            if int(pair_from) == int(pair_to):
                continue
            if abs(int(pair_from) - int(pair_to)) > int(max_class_diff):
                continue
            base_mask = (default_val.y_pred == int(pair_from)) & (val_split.y_pred == int(pair_to))
            if not np.any(base_mask):
                continue
            feature_arrays_val = {
                "ref_conf": default_val.conf,
                "ref_margin": default_val.margin,
                "ref_expected": default_val.expected,
                "alt_conf": val_split.conf,
                "alt_margin": val_split.margin,
                "alt_expected": val_split.expected,
            }
            feature_arrays_train = {
                "ref_conf": train_split.conf,
                "ref_margin": train_split.margin,
                "ref_expected": train_split.expected,
                "alt_conf": train_split.conf,
                "alt_margin": train_split.margin,
                "alt_expected": train_split.expected,
            }
            for feature_name in feature_names:
                thresholds = threshold_candidates(feature_arrays_val[feature_name][base_mask], max_thresholds_per_feature)
                for threshold in thresholds:
                    for op in ("<=", ">="):
                        pred_val, metrics_val = evaluate_single_rule(
                            default_val,
                            val_split,
                            pair_from=int(pair_from),
                            pair_to=int(pair_to),
                            feature_name=feature_name,
                            op=op,
                            threshold=float(threshold),
                        )
                        gap = _goal_gap(
                            metrics_val,
                            target_qwk=float(target_qwk),
                            target_accuracy=float(target_accuracy),
                            target_macro_f1=float(target_macro_f1),
                        )
                        if float(gap) > 0.0:
                            continue
                        train_mask = build_rule_mask(
                            current_pred=default_bundle["train"].y_pred.copy(),
                            default_split=default_bundle["train"],
                            candidate_split=train_split,
                            pair_from=int(pair_from),
                            pair_to=int(pair_to),
                            feature_name=feature_name,
                            op=op,
                            threshold=float(threshold),
                        )
                        val_mask = pred_val != default_val.y_pred
                        rules.append(
                            Rule(
                                name=build_rule_name(candidate_name, int(pair_from), int(pair_to), feature_name, op, float(threshold)),
                                candidate_name=candidate_name,
                                pair_from=int(pair_from),
                                pair_to=int(pair_to),
                                feature_name=feature_name,
                                op=op,
                                threshold=float(threshold),
                                val_switch_count=int(val_mask.sum()),
                                train_switch_count=int(train_mask.sum()),
                                val_metrics=serialize_metrics(metrics_val),
                            )
                        )
    deduped = deduplicate_rules(
        rules,
        default_val=default_val,
        candidate_val_splits={name: bundle["val"] for name, bundle in candidate_bundles.items()},
        target_qwk=target_qwk,
        target_accuracy=target_accuracy,
        target_macro_f1=target_macro_f1,
    )
    deduped = sorted(
        deduped,
        key=lambda rule: rule_rank_key(
            rule,
            target_qwk=target_qwk,
            target_accuracy=target_accuracy,
            target_macro_f1=target_macro_f1,
        ),
        reverse=True,
    )
    return deduped


def evaluate_rulesets(
    *,
    default_name: str,
    default_bundle: dict[str, SplitPrediction],
    candidate_bundles: dict[str, dict[str, SplitPrediction]],
    candidate_rules: list[Rule],
    max_rules: int,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> list[RuleSetResult]:
    results: list[RuleSetResult] = []
    for rule_count in range(1, int(max_rules) + 1):
        for idxs in combinations(range(len(candidate_rules)), rule_count):
            rules = [candidate_rules[idx] for idx in idxs]
            train_pred, train_probs, train_sources, train_rule_names, train_switches = apply_ruleset(
                default_split=default_bundle["train"],
                candidate_splits={name: bundle["train"] for name, bundle in candidate_bundles.items()},
                default_name=default_name,
                rules=rules,
            )
            val_pred, val_probs, val_sources, val_rule_names, val_switches = apply_ruleset(
                default_split=default_bundle["val"],
                candidate_splits={name: bundle["val"] for name, bundle in candidate_bundles.items()},
                default_name=default_name,
                rules=rules,
            )
            val_metrics = serialize_metrics(_compute_metrics(default_bundle["val"].y_true, val_pred))
            val_gap = _goal_gap(
                val_metrics,
                target_qwk=float(target_qwk),
                target_accuracy=float(target_accuracy),
                target_macro_f1=float(target_macro_f1),
            )
            if float(val_gap) > 0.0:
                continue
            test_pred, test_probs, test_sources, test_rule_names, test_switches = apply_ruleset(
                default_split=default_bundle["test"],
                candidate_splits={name: bundle["test"] for name, bundle in candidate_bundles.items()},
                default_name=default_name,
                rules=rules,
            )
            results.append(
                RuleSetResult(
                    rule_names=[rule.name for rule in rules],
                    rules=rules,
                    train_metrics=serialize_metrics(_compute_metrics(default_bundle["train"].y_true, train_pred)),
                    val_metrics=val_metrics,
                    test_metrics=serialize_metrics(_compute_metrics(default_bundle["test"].y_true, test_pred)),
                    train_switch_count=int(train_switches),
                    val_switch_count=int(val_switches),
                    test_switch_count=int(test_switches),
                    train_probs=train_probs,
                    val_probs=val_probs,
                    test_probs=test_probs,
                    train_pred=train_pred,
                    val_pred=val_pred,
                    test_pred=test_pred,
                    train_rule_names=train_rule_names,
                    val_rule_names=val_rule_names,
                    test_rule_names=test_rule_names,
                    train_sources=train_sources,
                    val_sources=val_sources,
                    test_sources=test_sources,
                )
            )
    return results


def result_rank_key(
    result: RuleSetResult,
    *,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> tuple[float, float, float, float, int, int]:
    val_gap = _goal_gap(
        result.val_metrics,
        target_qwk=float(target_qwk),
        target_accuracy=float(target_accuracy),
        target_macro_f1=float(target_macro_f1),
    )
    return (
        -float(val_gap),
        float(result.val_metrics["accuracy"]),
        float(result.val_metrics["qwk"]),
        float(result.val_metrics["macro_f1"]),
        int(result.train_switch_count),
        -len(result.rules),
    )


def conservative_rank_key(
    result: RuleSetResult,
    *,
    target_qwk: float,
    target_accuracy: float,
    target_macro_f1: float,
) -> tuple[float, int, int, float, float, float]:
    val_gap = _goal_gap(
        result.val_metrics,
        target_qwk=float(target_qwk),
        target_accuracy=float(target_accuracy),
        target_macro_f1=float(target_macro_f1),
    )
    return (
        -float(val_gap),
        -len(result.rules),
        int(result.train_switch_count),
        float(result.val_metrics["qwk"]),
        float(result.val_metrics["accuracy"]),
        float(result.val_metrics["macro_f1"]),
    )


def save_summary_csv(path: Path, results: list[RuleSetResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rule_count",
                "rule_names",
                "train_switch_count",
                "val_switch_count",
                "test_switch_count",
                "train_accuracy",
                "train_macro_f1",
                "train_qwk",
                "val_accuracy",
                "val_macro_f1",
                "val_qwk",
                "test_accuracy",
                "test_macro_f1",
                "test_qwk",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    len(result.rules),
                    " | ".join(result.rule_names),
                    int(result.train_switch_count),
                    int(result.val_switch_count),
                    int(result.test_switch_count),
                    float(result.train_metrics["accuracy"]),
                    float(result.train_metrics["macro_f1"]),
                    float(result.train_metrics["qwk"]),
                    float(result.val_metrics["accuracy"]),
                    float(result.val_metrics["macro_f1"]),
                    float(result.val_metrics["qwk"]),
                    float(result.test_metrics["accuracy"]),
                    float(result.test_metrics["macro_f1"]),
                    float(result.test_metrics["qwk"]),
                ]
            )


def save_candidate_rule_csv(path: Path, rules: list[Rule]) -> None:
    rows = []
    for rule in rules:
        row = serialize_rule(rule)
        row.update({f"val_{key}": value for key, value in row.pop("val_metrics").items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def result_to_summary(result: RuleSetResult) -> dict[str, object]:
    return {
        "rule_count": int(len(result.rules)),
        "rule_names": list(result.rule_names),
        "rules": [serialize_rule(rule) for rule in result.rules],
        "train_switch_count": int(result.train_switch_count),
        "val_switch_count": int(result.val_switch_count),
        "test_switch_count": int(result.test_switch_count),
        "train_metrics": serialize_metrics(result.train_metrics),
        "val_metrics": serialize_metrics(result.val_metrics),
        "test_metrics": serialize_metrics(result.test_metrics),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    default_candidate = parse_candidate(str(args.default_candidate))
    alt_candidates = [parse_candidate(item) for item in args.candidate]
    if not alt_candidates:
        raise ValueError("At least one --candidate is required.")

    default_raw = {
        "train": load_split(default_candidate.train_csv),
        "val": load_split(default_candidate.val_csv),
        "test": load_split(default_candidate.test_csv),
    }
    default_bundle = {split: build_split_prediction(df) for split, df in default_raw.items()}
    anchors = default_raw

    candidate_bundles = {
        candidate.name: load_candidate_bundle(candidate, anchors=anchors)
        for candidate in alt_candidates
    }

    candidate_rules = build_rules(
        default_bundle=default_bundle,
        candidate_bundles=candidate_bundles,
        max_thresholds_per_feature=int(args.max_thresholds_per_feature),
        max_class_diff=int(args.max_class_diff),
        target_qwk=float(args.target_qwk),
        target_accuracy=float(args.target_accuracy),
        target_macro_f1=float(args.target_macro_f1),
    )
    candidate_rules = candidate_rules[: int(args.candidate_rule_pool)]
    if not candidate_rules:
        raise RuntimeError("No target-passing single rules were found.")

    results = evaluate_rulesets(
        default_name=default_candidate.name,
        default_bundle=default_bundle,
        candidate_bundles=candidate_bundles,
        candidate_rules=candidate_rules,
        max_rules=int(args.max_rules),
        target_qwk=float(args.target_qwk),
        target_accuracy=float(args.target_accuracy),
        target_macro_f1=float(args.target_macro_f1),
    )
    if not results:
        raise RuntimeError("No target-passing rule sets were found.")

    results = sorted(
        results,
        key=lambda result: result_rank_key(
            result,
            target_qwk=float(args.target_qwk),
            target_accuracy=float(args.target_accuracy),
            target_macro_f1=float(args.target_macro_f1),
        ),
        reverse=True,
    )
    best = results[0]
    conservative = sorted(
        results,
        key=lambda result: conservative_rank_key(
            result,
            target_qwk=float(args.target_qwk),
            target_accuracy=float(args.target_accuracy),
            target_macro_f1=float(args.target_macro_f1),
        ),
        reverse=True,
    )[0]

    _save_prediction_csv(output_dir / "best_target_train_predictions.csv", default_bundle["train"].meta, best.train_pred, best.train_probs)
    _save_prediction_csv(output_dir / "best_target_val_predictions.csv", default_bundle["val"].meta, best.val_pred, best.val_probs)
    _save_prediction_csv(output_dir / "best_target_test_predictions.csv", default_bundle["test"].meta, best.test_pred, best.test_probs)
    save_metrics(output_dir / "best_target_train_metrics.json", best.train_metrics)
    save_metrics(output_dir / "best_target_val_metrics.json", best.val_metrics)
    save_metrics(output_dir / "best_target_test_metrics.json", best.test_metrics)

    save_switch_audit(
        output_dir / "best_target_train_switch_audit.csv",
        split=default_bundle["train"],
        base_pred=default_bundle["train"].y_pred,
        final_pred=best.train_pred,
        source_names=best.train_sources,
        rule_names=best.train_rule_names,
    )
    save_switch_audit(
        output_dir / "best_target_val_switch_audit.csv",
        split=default_bundle["val"],
        base_pred=default_bundle["val"].y_pred,
        final_pred=best.val_pred,
        source_names=best.val_sources,
        rule_names=best.val_rule_names,
    )
    save_switch_audit(
        output_dir / "best_target_test_switch_audit.csv",
        split=default_bundle["test"],
        base_pred=default_bundle["test"].y_pred,
        final_pred=best.test_pred,
        source_names=best.test_sources,
        rule_names=best.test_rule_names,
    )

    save_candidate_rule_csv(output_dir / "candidate_rules.csv", candidate_rules)
    save_summary_csv(output_dir / "rule_router_summary.csv", results[: int(args.top_k)])

    summary = {
        "default_candidate": default_candidate.name,
        "alternative_candidates": [candidate.name for candidate in alt_candidates],
        "search_config": {
            "max_rules": int(args.max_rules),
            "candidate_rule_pool": int(args.candidate_rule_pool),
            "max_thresholds_per_feature": int(args.max_thresholds_per_feature),
            "max_class_diff": int(args.max_class_diff),
            "target_qwk": float(args.target_qwk),
            "target_accuracy": float(args.target_accuracy),
            "target_macro_f1": float(args.target_macro_f1),
        },
        "num_candidate_rules": int(len(candidate_rules)),
        "num_target_passing_rulesets": int(len(results)),
        "best_result": result_to_summary(best),
        "best_conservative_result": result_to_summary(conservative),
        "top_rulesets": [result_to_summary(result) for result in results[: int(args.top_k)]],
    }
    (output_dir / "rule_router_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
