#!/usr/bin/env python
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "final" / "artifacts"


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    group: str
    source_dir: str
    role: str
    prediction_csvs: dict[str, str]
    summary_path: str | None = None
    summary_kind: str | None = None


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def qwk(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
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


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    scores: list[float] = []
    for cls in range(num_classes):
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        scores.append(2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0)
    return float(np.mean(scores))


def compute_metrics_from_prediction_csv(path: Path) -> dict[str, float]:
    df = pd.read_csv(path)
    y_true = df["y_true"].to_numpy(dtype=np.int64)
    y_pred = df["y_pred"].to_numpy(dtype=np.int64)
    probs = df[[f"prob_KL{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "qwk": qwk(y_true, y_pred),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "ovr_macro_auc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
    }


def format_cutpoints(values: list[float] | None) -> str:
    if not values:
        return ""
    return "|".join(f"{float(v):.6f}" for v in values)


def infer_module_metadata(spec: RunSpec, summary: dict | None) -> dict[str, str]:
    if spec.run_id == "meta6":
        return {
            "feature_mode": "linear_meta_fusion",
            "decode_mode": "expected_cut",
            "has_cutpoints": "yes",
            "cutpoints": format_cutpoints(summary.get("cutpoints") if summary else None),
            "input_candidates": "|".join(summary.get("trial", {}).get("candidate_names", [])) if summary else "",
            "best13_weight": "0.886538777381",
            "in_best13": "yes",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "dominant component of best13",
        }
    if spec.run_id == "stack18":
        top = summary.get("top_rows", [{}])[0] if summary else {}
        return {
            "feature_mode": str(summary.get("feature_mode", "")),
            "decode_mode": str(top.get("decode_mode", "")),
            "has_cutpoints": "yes" if top.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(top.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "0.107625704530",
            "in_best13": "yes",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "secondary ordinal-feature component of best13",
        }
    if spec.run_id == "softldcal":
        top = summary.get("top_rows", [{}])[0] if summary else {}
        return {
            "feature_mode": str(summary.get("feature_mode", "")),
            "decode_mode": str(top.get("decode_mode", "")),
            "has_cutpoints": "yes" if top.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(top.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "0.005835518089",
            "in_best13": "yes",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "small calibration component of best13",
        }
    if spec.run_id == "teacher11":
        top = summary.get("top_rows", [{}])[0] if summary else {}
        return {
            "feature_mode": str(summary.get("feature_mode", "")),
            "decode_mode": str(top.get("decode_mode", "")),
            "has_cutpoints": "yes" if top.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(top.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "0.0",
            "in_best13": "no",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "auxiliary candidate for router search and comparison",
        }
    if spec.run_id == "c011":
        top = summary.get("top_rows", [{}])[0] if summary else {}
        return {
            "feature_mode": str(summary.get("feature_mode", "")),
            "decode_mode": str(top.get("decode_mode", "")),
            "has_cutpoints": "yes" if top.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(top.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "0.0",
            "in_best13": "no",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "high-AUC auxiliary candidate not promoted into best13",
        }
    if spec.run_id == "cut6":
        best = summary.get("best_by_rank_objective", {}) if summary else {}
        return {
            "feature_mode": "single_main_expected_cut",
            "decode_mode": str(best.get("mode", "")),
            "has_cutpoints": "yes" if best.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(best.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "0.0",
            "in_best13": "no",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "ordinal cutpoint control around main candidate",
        }
    if spec.run_id == "best13":
        best = summary.get("best_by_rank_objective", {}) if summary else {}
        return {
            "feature_mode": "probability_blend",
            "decode_mode": str(best.get("mode", "")),
            "has_cutpoints": "yes" if best.get("cutpoints") else "no",
            "cutpoints": format_cutpoints(best.get("cutpoints")),
            "input_candidates": "|".join(item["name"] for item in summary.get("candidates", [])) if summary else "",
            "best13_weight": "1.0",
            "in_best13": "self",
            "uses_target_train_labels": "yes",
            "target_val_for_selection": "yes",
            "target_test_for_selection": "no",
            "role_in_final_pipeline": "default predictor for final rule router",
        }
    raise ValueError(f"Unknown run_id for module metadata: {spec.run_id}")


def build_innovation1_module_breakdown() -> None:
    specs = [
        RunSpec(
            run_id="meta6",
            group="Innovation1 module",
            source_dir="D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport",
            role="meta fusion export",
            prediction_csvs={
                "train": "D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport/best_target_train_predictions.csv",
                "val": "D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport/best_target_val_predictions.csv",
                "test": "D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport/best_target_test_predictions.csv",
            },
            summary_path="D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport/meta_fusion_export_summary.json",
            summary_kind="meta_fusion_export",
        ),
        RunSpec(
            run_id="stack18",
            group="Innovation1 module",
            source_dir="D3/stack_round18_top5train_goal070_ordfeat",
            role="ordinal-feature stacking",
            prediction_csvs={
                "train": "D3/stack_round18_top5train_goal070_ordfeat/best_target_train_predictions.csv",
                "val": "D3/stack_round18_top5train_goal070_ordfeat/best_target_val_predictions.csv",
                "test": "D3/stack_round18_top5train_goal070_ordfeat/best_target_test_predictions.csv",
            },
            summary_path="D3/stack_round18_top5train_goal070_ordfeat/stacking_summary.json",
            summary_kind="stacking",
        ),
        RunSpec(
            run_id="softldcal",
            group="Innovation1 module",
            source_dir="D3/stack_round16_softldcal_hiacc_repro",
            role="soft label distribution calibration stack",
            prediction_csvs={
                "train": "D3/stack_round16_softldcal_hiacc_repro/best_target_train_predictions.csv",
                "val": "D3/stack_round16_softldcal_hiacc_repro/best_target_val_predictions.csv",
                "test": "D3/stack_round16_softldcal_hiacc_repro/best_target_test_predictions.csv",
            },
            summary_path="D3/stack_round16_softldcal_hiacc_repro/stacking_summary.json",
            summary_kind="stacking",
        ),
        RunSpec(
            run_id="teacher11",
            group="Innovation1 module",
            source_dir="D3/stack_round16_teacher11_hiacc_repro",
            role="teacher-focused ordinal stack",
            prediction_csvs={
                "train": "D3/stack_round16_teacher11_hiacc_repro/best_target_train_predictions.csv",
                "val": "D3/stack_round16_teacher11_hiacc_repro/best_target_val_predictions.csv",
                "test": "D3/stack_round16_teacher11_hiacc_repro/best_target_test_predictions.csv",
            },
            summary_path="D3/stack_round16_teacher11_hiacc_repro/stacking_summary.json",
            summary_kind="stacking",
        ),
        RunSpec(
            run_id="c011",
            group="Innovation1 module",
            source_dir="D3/stack_goalfix_fullfamily_c011_withtrain",
            role="goal-fixed calibration family candidate",
            prediction_csvs={
                "train": "D3/stack_goalfix_fullfamily_c011_withtrain/best_target_train_predictions.csv",
                "val": "D3/stack_goalfix_fullfamily_c011_withtrain/best_target_val_predictions.csv",
                "test": "D3/stack_goalfix_fullfamily_c011_withtrain/best_target_test_predictions.csv",
            },
            summary_path="D3/stack_goalfix_fullfamily_c011_withtrain/stacking_summary.json",
            summary_kind="stacking",
        ),
        RunSpec(
            run_id="cut6",
            group="Innovation1 module",
            source_dir="D3/cutpoint_round6_stack14_refined_fixed",
            role="single-main cutpoint control",
            prediction_csvs={
                "train": "D3/cutpoint_round6_stack14_refined_fixed/best_target_train_predictions.csv",
                "val": "D3/cutpoint_round6_stack14_refined_fixed/best_target_val_predictions.csv",
                "test": "D3/cutpoint_round6_stack14_refined_fixed/best_target_test_predictions.csv",
            },
            summary_path="D3/cutpoint_round6_stack14_refined_fixed/prob_blend_summary.json",
            summary_kind="prob_blend",
        ),
        RunSpec(
            run_id="best13",
            group="Innovation1 anchor",
            source_dir="D3/prob_blend_round13_randomlocal_goal085_acc070",
            role="final default probability-fusion predictor",
            prediction_csvs={
                "train": "D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_train_predictions.csv",
                "val": "D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_val_predictions.csv",
                "test": "D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_test_predictions.csv",
            },
            summary_path="D3/prob_blend_round13_randomlocal_goal085_acc070/prob_blend_summary.json",
            summary_kind="prob_blend",
        ),
    ]

    rows: list[dict[str, object]] = []
    for spec in specs:
        summary = load_json(ROOT / spec.summary_path) if spec.summary_path else None
        metadata = infer_module_metadata(spec, summary)
        metrics = {
            split: compute_metrics_from_prediction_csv(ROOT / rel_path)
            for split, rel_path in spec.prediction_csvs.items()
        }
        row: dict[str, object] = {
            "run_id": spec.run_id,
            "group": spec.group,
            "role": spec.role,
            "source_dir": spec.source_dir,
            "summary_kind": spec.summary_kind or "",
            "summary_path": spec.summary_path or "",
            "feature_mode": metadata["feature_mode"],
            "decode_mode": metadata["decode_mode"],
            "has_cutpoints": metadata["has_cutpoints"],
            "cutpoints": metadata["cutpoints"],
            "input_candidates": metadata["input_candidates"],
            "uses_target_train_labels": metadata["uses_target_train_labels"],
            "target_val_for_selection": metadata["target_val_for_selection"],
            "target_test_for_selection": metadata["target_test_for_selection"],
            "in_best13": metadata["in_best13"],
            "best13_weight": metadata["best13_weight"],
            "role_in_final_pipeline": metadata["role_in_final_pipeline"],
        }
        for split in ("train", "val", "test"):
            row.update({f"{split}_{key}": value for key, value in metrics[split].items()})
        rows.append(row)

    fieldnames = [
        "run_id",
        "group",
        "role",
        "source_dir",
        "summary_kind",
        "summary_path",
        "feature_mode",
        "decode_mode",
        "has_cutpoints",
        "cutpoints",
        "input_candidates",
        "uses_target_train_labels",
        "target_val_for_selection",
        "target_test_for_selection",
        "in_best13",
        "best13_weight",
        "role_in_final_pipeline",
        "train_accuracy",
        "train_macro_f1",
        "train_qwk",
        "train_mae",
        "train_ovr_macro_auc",
        "val_accuracy",
        "val_macro_f1",
        "val_qwk",
        "val_mae",
        "val_ovr_macro_auc",
        "test_accuracy",
        "test_macro_f1",
        "test_qwk",
        "test_mae",
        "test_ovr_macro_auc",
    ]
    with (ARTIFACT_DIR / "innovation1_module_breakdown.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_auc_summary() -> None:
    specs = [
        RunSpec(
            run_id="best13",
            group="Innovation1 anchor",
            source_dir="D3/prob_blend_round13_randomlocal_goal085_acc070",
            role="default predictor before routing",
            prediction_csvs={
                "val": "D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_val_predictions.csv",
                "test": "D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_test_predictions.csv",
            },
        ),
        RunSpec(
            run_id="one_rule_promoted",
            group="Rule-router control",
            source_dir="final/controls/rule_router_one_rule_max1",
            role="best target-passing one-rule control",
            prediction_csvs={
                "val": "final/controls/rule_router_one_rule_max1/best_target_val_predictions.csv",
                "test": "final/controls/rule_router_one_rule_max1/best_target_test_predictions.csv",
            },
        ),
        RunSpec(
            run_id="two_rule",
            group="Rule-router control",
            source_dir="final/controls/rule_router_two_rule_max2",
            role="two-rule middle control",
            prediction_csvs={
                "val": "final/controls/rule_router_two_rule_max2/best_target_val_predictions.csv",
                "test": "final/controls/rule_router_two_rule_max2/best_target_test_predictions.csv",
            },
        ),
        RunSpec(
            run_id="three_rule_final",
            group="Rule-router final",
            source_dir="final",
            role="promoted final three-rule router",
            prediction_csvs={
                "val": "final/artifacts/best_target_val_predictions.csv",
                "test": "final/artifacts/best_target_test_predictions.csv",
            },
        ),
        RunSpec(
            run_id="unconstrained_maxclassdiff4",
            group="Rule-router control",
            source_dir="final/controls/rule_router_unconstrained_maxclassdiff4",
            role="relaxed class-diff control",
            prediction_csvs={
                "val": "final/controls/rule_router_unconstrained_maxclassdiff4/best_target_val_predictions.csv",
                "test": "final/controls/rule_router_unconstrained_maxclassdiff4/best_target_test_predictions.csv",
            },
        ),
    ]

    rows: list[dict[str, object]] = []
    for spec in specs:
        for split, rel_path in spec.prediction_csvs.items():
            metrics = compute_metrics_from_prediction_csv(ROOT / rel_path)
            rows.append(
                {
                    "run_id": spec.run_id,
                    "group": spec.group,
                    "role": spec.role,
                    "split": split,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "qwk": metrics["qwk"],
                    "mae": metrics["mae"],
                    "ovr_macro_auc": metrics["ovr_macro_auc"],
                }
            )

    with (ARTIFACT_DIR / "d3_auc_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_id", "group", "role", "split", "accuracy", "macro_f1", "qwk", "mae", "ovr_macro_auc"],
        )
        writer.writeheader()
        writer.writerows(rows)


def build_switch_case_examples() -> None:
    sources = [
        ("val", ROOT / "final" / "artifacts" / "best_target_val_switch_audit.csv"),
        ("test", ROOT / "final" / "artifacts" / "best_target_test_switch_audit.csv"),
    ]
    rows: list[dict[str, object]] = []
    for split, path in sources:
        df = pd.read_csv(path)
        for item in df.to_dict(orient="records"):
            base_abs = abs(int(item["base_pred"]) - int(item["y_true"]))
            final_abs = abs(int(item["final_pred"]) - int(item["y_true"]))
            if final_abs < base_abs:
                effect = "helpful"
            elif final_abs > base_abs:
                effect = "harmful"
            else:
                effect = "neutral"
            if effect == "helpful" and int(item["final_pred"]) == int(item["y_true"]):
                outcome = "full_correction"
            elif effect == "helpful":
                outcome = "partial_correction"
            elif effect == "harmful":
                outcome = "over_correction"
            else:
                outcome = "no_distance_change"
            rows.append(
                {
                    "split": split,
                    "patient_id": item["patient_id"],
                    "image_path": item["image_path"],
                    "y_true": int(item["y_true"]),
                    "base_pred": int(item["base_pred"]),
                    "final_pred": int(item["final_pred"]),
                    "rule_name": item["rule_name"],
                    "prob_source": item["prob_source"],
                    "base_expected_kl": float(item["base_expected_kl"]),
                    "base_conf": float(item["base_conf"]),
                    "base_margin": float(item["base_margin"]),
                    "base_correct": int(item["base_pred"]) == int(item["y_true"]),
                    "final_correct": int(item["final_pred"]) == int(item["y_true"]),
                    "base_abs_error": base_abs,
                    "final_abs_error": final_abs,
                    "effect": effect,
                    "outcome_type": outcome,
                    "selection_note": "all switched final-router cases; full audit because count is small",
                }
            )

    rows.sort(key=lambda item: (item["split"], item["rule_name"], item["effect"], item["patient_id"]))
    with (ARTIFACT_DIR / "rule_switch_case_examples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "patient_id",
                "image_path",
                "y_true",
                "base_pred",
                "final_pred",
                "rule_name",
                "prob_source",
                "base_expected_kl",
                "base_conf",
                "base_margin",
                "base_correct",
                "final_correct",
                "base_abs_error",
                "final_abs_error",
                "effect",
                "outcome_type",
                "selection_note",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    build_innovation1_module_breakdown()
    build_auc_summary()
    build_switch_case_examples()


if __name__ == "__main__":
    main()
