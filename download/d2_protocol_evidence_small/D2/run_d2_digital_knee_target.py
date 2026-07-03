#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.exceptions import UndefinedMetricWarning
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
EXP_ROOT = Path("/data/home/panxing/pythonProject/exp-draft")
M0_ROOT = EXP_ROOT / "m0"
PYTHON = Path("/data/home/panxing/miniconda3/envs/sota/bin/python")
MPLCONFIGDIR = ROOT / ".mplconfig"

RAW_TARGET_ALL_CSV = Path("/data/home/panxing/pythonProject/KneeXray/data/source_B/source_B_external.csv")
RAW_TARGET_SPLIT_BASE_CSV = Path("/data/home/panxing/pythonProject/KneeXray/data/source_B/source_B_external_split.csv")
RAW_TARGET_IMAGE_ROOT = Path("/data/home/panxing/pythonProject/KneeXray/data/source_B")

TARGET_RAW_SPLIT_CSV = ROOT / "digital_knee_target_raw_split.csv"
TARGET_IDSPAE_RECON_ROOT = ROOT / "recon" / "source_B_idspae_recon_images"
TARGET_IDSPAE_RECON_SPLIT_CSV = ROOT / "digital_knee_target_idspae_recon_split.csv"
TARGET_NCBT_IDSPAE_RECON_ROOT = ROOT / "recon" / "source_B_ncbt_idspae_recon_images"
TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV = ROOT / "digital_knee_target_ncbt_idspae_recon_split.csv"
SUPPORT_SET_DIR = ROOT / "support_sets"

PROTOCOL_AB_TABLE = ROOT / "protocol_ab_main_table.csv"
PROTOCOL_C_TABLE = ROOT / "protocol_c_main_table.csv"
PROTOCOL_C_MEAN_TABLE = ROOT / "protocol_c_mean_table.csv"
SUMMARY_JSON = ROOT / "d2_experiment_summary.json"
AUDIT_JSON = ROOT / "d2_protocol_audit.json"
README_PATH = ROOT / "README.md"

SUPPORT_SHOTS = (5, 10)
SUPPORT_SEEDS = (42, 52, 62)
IMAGE_BOOTSTRAP_REPS = 400

if str(M0_ROOT) not in sys.path:
    sys.path.insert(0, str(M0_ROOT))
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

os.environ.setdefault("PYTHONPATH", str(M0_ROOT))
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

from kl_fusenet_repro.data.dataset import KneeXrayDataset  # noqa: E402
from kl_fusenet_repro.data.transforms import build_transform  # noqa: E402
from kl_fusenet_repro.evaluate_external import evaluate_once  # noqa: E402
from kl_fusenet_repro.losses.multitask_loss import KLFuseNetOrdinalOnlyLoss  # noqa: E402
from kl_fusenet_repro.models.build import build_model  # noqa: E402
from kl_fusenet_repro.utils.checkpoint import load_model_checkpoint  # noqa: E402
from kl_fusenet_repro.utils.config import load_config  # noqa: E402
from kl_fusenet_repro.utils.extended_metrics import compute_external_metrics  # noqa: E402
from kl_fusenet_repro.utils.prediction import decode_ordinal, decode_outputs, tune_ordinal_cutpoints  # noqa: E402
from kl_fusenet_repro.utils.seed import seed_everything, seed_worker  # noqa: E402
from m3.run_m3_idspae import make_recon_csv as make_idspae_recon_csv  # noqa: E402
from m3.run_m3_idspae import reconstruct_images as reconstruct_idspae_images  # noqa: E402
from m4.run_m4_ncbt_idspae import make_recon_csv as make_ncbt_idspae_recon_csv  # noqa: E402
from m4.run_m4_ncbt_idspae import reconstruct_images as reconstruct_ncbt_idspae_images  # noqa: E402


@dataclass(frozen=True)
class ZeroShotSpec:
    stage: str
    label: str
    group: str
    description: str
    config: Path
    checkpoint: Path
    source_metrics_path: Path
    cutpoints_json: Path | None
    target_kind: str
    custom_cutpoints: tuple[float, float, float, float] | None = None


ZERO_SHOT_SPECS: tuple[ZeroShotSpec, ...] = (
    ZeroShotSpec(
        stage="m1",
        label="M1",
        group="Protocol A",
        description="source-only zero-shot baseline",
        config=EXP_ROOT / "exp-v2" / "m1" / "run_kl_fusenet_source_a_source_only" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m1" / "run_kl_fusenet_source_a_source_only" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m1" / "run_kl_fusenet_source_a_source_only" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "exp-v2" / "m1" / "run_kl_fusenet_source_a_source_only" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="raw",
    ),
    ZeroShotSpec(
        stage="m2",
        label="M2",
        group="Protocol A",
        description="NCBT-only zero-shot ablation",
        config=EXP_ROOT / "m2" / "run_kl_fusenet_source_a_ncbt_only" / "config.yaml",
        checkpoint=EXP_ROOT / "m2" / "run_kl_fusenet_source_a_ncbt_only" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "m2" / "run_kl_fusenet_source_a_ncbt_only" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "m2" / "run_kl_fusenet_source_a_ncbt_only" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="raw",
    ),
    ZeroShotSpec(
        stage="m3",
        label="M3",
        group="Protocol A",
        description="IDSP-AE-only zero-shot ablation",
        config=EXP_ROOT / "m3" / "run_kl_fusenet_source_a_idspae_only" / "config.yaml",
        checkpoint=EXP_ROOT / "m3" / "run_kl_fusenet_source_a_idspae_only" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "m3" / "run_kl_fusenet_source_a_idspae_only" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "m3" / "run_kl_fusenet_source_a_idspae_only" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="idspae_recon",
    ),
    ZeroShotSpec(
        stage="m4",
        label="M4",
        group="Protocol A",
        description="Innovation 1: NCBT + IDSP-AE",
        config=EXP_ROOT / "m4" / "run_kl_fusenet_source_a_ncbt_idspae" / "config.yaml",
        checkpoint=EXP_ROOT / "m4" / "run_kl_fusenet_source_a_ncbt_idspae" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "m4" / "run_kl_fusenet_source_a_ncbt_idspae" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "m4" / "run_kl_fusenet_source_a_ncbt_idspae" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="ncbt_idspae_recon",
    ),
    ZeroShotSpec(
        stage="m5",
        label="M5",
        group="Protocol B",
        description="ordinal head baseline",
        config=EXP_ROOT / "exp-v2" / "m5" / "run_kl_fusenet_source_a_ordinal_head" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m5" / "run_kl_fusenet_source_a_ordinal_head" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m5" / "run_kl_fusenet_source_a_ordinal_head" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "exp-v2" / "m5" / "run_kl_fusenet_source_a_ordinal_head" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="raw",
    ),
    ZeroShotSpec(
        stage="m6",
        label="M6",
        group="Protocol B",
        description="prototype calibration baseline",
        config=EXP_ROOT / "exp-v2" / "m6" / "run_kl_fusenet_source_a_prototype_calibration" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m6" / "run_kl_fusenet_source_a_prototype_calibration" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m6" / "run_kl_fusenet_source_a_prototype_calibration" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "exp-v2" / "m6" / "run_kl_fusenet_source_a_prototype_calibration" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="raw",
    ),
    ZeroShotSpec(
        stage="m7",
        label="M7",
        group="Protocol B",
        description="Innovation 2 only: tuned gap-init + KL1-focused cutpoints",
        config=EXP_ROOT / "exp-v2" / "m7" / "run_kl_fusenet_source_a_innovation2_tuned_gapinitm6" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m7" / "run_kl_fusenet_source_a_innovation2_tuned_gapinitm6" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m7" / "run_kl_fusenet_source_a_innovation2_tuned_gapinitm6" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=None,
        target_kind="raw",
        custom_cutpoints=(0.20, 0.525, 0.55, 0.55),
    ),
    ZeroShotSpec(
        stage="m8",
        label="M8",
        group="Protocol B",
        description="Innovation 1 backbone + ordinal head",
        config=EXP_ROOT / "exp-v2" / "m8" / "run_kl_fusenet_source_a_innovation1_ordinal_head" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m8" / "run_kl_fusenet_source_a_innovation1_ordinal_head" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m8" / "run_kl_fusenet_source_a_innovation1_ordinal_head" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "exp-v2" / "m8" / "run_kl_fusenet_source_a_innovation1_ordinal_head" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="ncbt_idspae_recon",
    ),
    ZeroShotSpec(
        stage="m9",
        label="M9",
        group="Protocol B",
        description="Innovation 1 + Innovation 2 full zero-shot model",
        config=EXP_ROOT / "exp-v2" / "m9" / "run_kl_fusenet_source_a_full_model_localprob" / "config.yaml",
        checkpoint=EXP_ROOT / "exp-v2" / "m9" / "run_kl_fusenet_source_a_full_model_localprob" / "checkpoints" / "best.pt",
        source_metrics_path=EXP_ROOT / "exp-v2" / "m9" / "run_kl_fusenet_source_a_full_model_localprob" / "eval_test_tuned" / "test_metrics.json",
        cutpoints_json=EXP_ROOT / "exp-v2" / "m9" / "run_kl_fusenet_source_a_full_model_localprob" / "eval_val_tuned" / "val_cutpoints.json",
        target_kind="ncbt_idspae_recon",
    ),
)


def _save_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def clone_cfg(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg))


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def get_model_input_branches(cfg: dict) -> list[str]:
    model_cfg = cfg.get("model", {})
    if str(model_cfg.get("name", "kl_fusenet")).lower() != "kl_fusenet":
        return ["global"]
    data_branches = cfg.get("data", {}).get("region_branches")
    fusion_branches = model_cfg.get("feature_fusion", {}).get("branches")
    branches = data_branches or fusion_branches or ["global", "left", "right"]
    return [str(branch).lower() for branch in branches]


def forward_model(model: torch.nn.Module, cfg: dict, batch: dict) -> dict[str, torch.Tensor]:
    model_name = str(cfg["model"].get("name", "kl_fusenet")).lower()
    if model_name == "kl_fusenet":
        branch_inputs = {branch: batch[branch] for branch in get_model_input_branches(cfg)}
        return model(branch_inputs)
    raise ValueError(f"Unsupported model for D2: {model_name}")


def _ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float | None:
    if len(y_true) == 0 or probs.size == 0:
        return None
    probs = np.asarray(probs, dtype=np.float64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for start, end in zip(bins[:-1], bins[1:]):
        if end >= 1.0:
            mask = (confidences >= start) & (confidences <= end)
        else:
            mask = (confidences >= start) & (confidences < end)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correctness[mask].mean() - confidences[mask].mean())
    return float(ece)


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float | None:
    if len(y_true) == 0 or probs.size == 0:
        return None
    probs = np.asarray(probs, dtype=np.float64)
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _nll(y_true: np.ndarray, probs: np.ndarray) -> float | None:
    if len(y_true) == 0 or probs.size == 0:
        return None
    probs = np.asarray(probs, dtype=np.float64)
    chosen = np.clip(probs[np.arange(len(y_true)), y_true], 1e-8, 1.0)
    return float(-np.log(chosen).mean())


def _image_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    seed: int = 42,
    n_bootstrap: int = IMAGE_BOOTSTRAP_REPS,
) -> dict:
    rng = np.random.default_rng(seed)
    n = int(len(y_true))
    payload = {
        "bootstrap_unit": "image",
        "n_samples": n,
        "n_bootstrap": int(n_bootstrap),
        "ci95": {},
    }
    buckets = {
        "qwk": [],
        "macro_f1": [],
        "mae": [],
        "adjacent_error_ratio": [],
        "ovr_macro_auc": [],
        "ece": [],
    }
    binary_probs = probs[:, 2:].sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UndefinedMetricWarning)
        for _ in range(int(n_bootstrap)):
            indices = rng.integers(0, n, size=n)
            boot_metrics = compute_external_metrics(
                y_true=y_true[indices],
                y_pred=y_pred[indices],
                class_probs=probs[indices],
                binary_probs=binary_probs[indices],
                num_classes=5,
            )
            buckets["qwk"].append(boot_metrics.get("qwk"))
            buckets["macro_f1"].append(boot_metrics.get("macro_f1"))
            buckets["mae"].append(boot_metrics.get("mae"))
            buckets["adjacent_error_ratio"].append(boot_metrics.get("adjacent_error_ratio"))
            buckets["ovr_macro_auc"].append(boot_metrics.get("ovr_macro_auc"))
            buckets["ece"].append(_ece(y_true[indices], probs[indices]))
    for key, values in buckets.items():
        valid = np.asarray([float(v) for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
        payload["ci95"][key] = {
            "valid_replicates": int(valid.shape[0]),
            "lower": None if valid.size == 0 else float(np.quantile(valid, 0.025)),
            "upper": None if valid.size == 0 else float(np.quantile(valid, 0.975)),
        }
    return payload


def build_dataset(cfg: dict, csv_path: Path, split: str, mode: str, image_root: Path | None) -> KneeXrayDataset:
    work_cfg = clone_cfg(cfg)
    work_cfg["data"]["csv"] = str(csv_path)
    if image_root is None:
        work_cfg["data"]["image_root"] = None
    else:
        work_cfg["data"]["image_root"] = str(image_root)
    transform = build_transform(work_cfg, mode=mode, tta_count=1)
    data_cfg = work_cfg["data"]
    return KneeXrayDataset(
        csv_path=csv_path,
        split=split,
        image_root=image_root,
        transform=transform,
        split_column=data_cfg.get("split_column", "split"),
        image_column=data_cfg.get("image_column", "image_path"),
        label_column=data_cfg.get("label_column", "kl_grade"),
        patient_column=data_cfg.get("patient_column", "patient_id"),
        side_column=data_cfg.get("side_column", "side"),
        center_column=data_cfg.get("center_column"),
        strict=bool(data_cfg.get("strict", True)),
    )


def make_loader(dataset: KneeXrayDataset, batch_size: int, shuffle: bool, seed: int, num_workers: int = 0) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    kwargs = dict(
        batch_size=max(int(batch_size), 1),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=bool(num_workers > 0),
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def load_stage_model(cfg: dict, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(cfg["model"]).to(device)
    load_model_checkpoint(model, checkpoint, use_ema=True, strict=False, map_location=str(device))
    model.eval()
    return model


def collect_predictions(
    model: torch.nn.Module,
    cfg: dict,
    dataset: KneeXrayDataset,
    device: torch.device,
    cutpoints: Iterable[float] | None,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> dict:
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)
    eval_cfg = clone_cfg(cfg)
    if cutpoints is not None:
        eval_cfg.setdefault("model", {}).setdefault("fusion", {})["cutpoints"] = [float(x) for x in cutpoints]

    arrays: dict[str, list] = {
        "y_true": [],
        "y_pred": [],
        "expected_kl": [],
        "binary_prob": [],
        "features": [],
        "ordinal_logits": [],
        "patient_id": [],
        "image_path": [],
        "side": [],
    }
    probs_list: list[np.ndarray] = []

    amp_enabled = device.type == "cuda"
    with torch.no_grad():
        iterator = tqdm(loader, desc="collect", leave=False)
        for raw_batch in iterator:
            batch = move_batch_to_device(dict(raw_batch), device)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = forward_model(model, cfg, batch)
            decoded = decode_outputs({k: v.detach() for k, v in outputs.items() if torch.is_tensor(v)}, eval_cfg)
            arrays["y_true"].append(batch["label"].detach().cpu().numpy().astype(int))
            arrays["y_pred"].append(decoded["pred"].detach().cpu().numpy().astype(int))
            arrays["expected_kl"].append(decoded["expected_kl"].detach().cpu().numpy())
            arrays["binary_prob"].append(decoded["binary_prob"].detach().cpu().numpy())
            arrays["features"].append(outputs["features"].detach().cpu().numpy())
            arrays["ordinal_logits"].append(outputs["ordinal_logits"].detach().cpu().numpy())
            arrays["patient_id"].extend([str(x) for x in raw_batch["patient_id"]])
            arrays["image_path"].extend([str(x) for x in raw_batch["image_path"]])
            arrays["side"].extend([str(x) for x in raw_batch["side"]])
            probs_list.append(decoded["class_probs"].detach().cpu().numpy())

    result = {
        "y_true": np.concatenate(arrays["y_true"], axis=0),
        "y_pred": np.concatenate(arrays["y_pred"], axis=0),
        "expected_kl": np.concatenate(arrays["expected_kl"], axis=0),
        "binary_prob": np.concatenate(arrays["binary_prob"], axis=0),
        "class_probs": np.concatenate(probs_list, axis=0),
        "features": np.concatenate(arrays["features"], axis=0),
        "ordinal_logits": np.concatenate(arrays["ordinal_logits"], axis=0),
        "patient_id": arrays["patient_id"],
        "image_path": arrays["image_path"],
        "side": arrays["side"],
    }
    return result


def compute_metrics_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_probs: np.ndarray,
    expected_kl: np.ndarray | None = None,
    extra: dict | None = None,
) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UndefinedMetricWarning)
        metrics = compute_external_metrics(
            y_true=y_true.astype(int),
            y_pred=y_pred.astype(int),
            class_probs=class_probs.astype(np.float64),
            binary_probs=class_probs[:, 2:].sum(axis=1).astype(np.float64),
            num_classes=5,
        )
    metrics["ece"] = _ece(y_true, class_probs)
    metrics["brier"] = _brier(y_true, class_probs)
    metrics["nll"] = _nll(y_true, class_probs)
    metrics["num_samples"] = int(len(y_true))
    if expected_kl is not None:
        metrics["expected_kl_mean"] = float(np.mean(expected_kl))
    if extra:
        metrics.update(extra)
    return metrics


def save_prediction_bundle(
    output_dir: Path,
    split_name: str,
    collected: dict,
    metrics: dict,
    cutpoints: Iterable[float] | None = None,
    bootstrap: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "patient_id": collected["patient_id"],
            "image_path": collected["image_path"],
            "side": collected["side"],
            "y_true": collected["y_true"].astype(int),
            "y_pred": collected["y_pred"].astype(int),
            "expected_kl": collected["expected_kl"].astype(np.float32),
            "kl_ge2_prob": collected["binary_prob"].astype(np.float32),
        }
    )
    pred_df["abs_error"] = (pred_df["y_true"] - pred_df["y_pred"]).abs()
    for cls in range(collected["class_probs"].shape[1]):
        pred_df[f"prob_KL{cls}"] = collected["class_probs"][:, cls]
    pred_path = output_dir / f"{split_name}_predictions.csv"
    metrics_path = output_dir / f"{split_name}_metrics.json"
    pred_df.to_csv(pred_path, index=False)
    _save_json(metrics_path, metrics)
    paths = {
        "predictions_path": str(pred_path),
        "metrics_path": str(metrics_path),
    }
    if cutpoints is not None:
        cut_path = output_dir / f"{split_name}_cutpoints.json"
        _save_json(cut_path, {"split": split_name, "cutpoints": [float(x) for x in cutpoints]})
        paths["cutpoints_path"] = str(cut_path)
    if bootstrap:
        ci = _image_bootstrap_ci(
            y_true=collected["y_true"],
            y_pred=collected["y_pred"],
            probs=collected["class_probs"],
        )
        ci_path = output_dir / f"{split_name}_image_bootstrap_ci.json"
        _save_json(ci_path, ci)
        paths["bootstrap_ci_path"] = str(ci_path)
    return paths


def tune_expected_cutpoints(scores: np.ndarray, y_true: np.ndarray, grid: np.ndarray | None = None, passes: int = 3) -> list[float]:
    if grid is None:
        grid = np.linspace(0.25, 3.75, 29)
    cuts = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)

    def predict(local_cuts: np.ndarray) -> np.ndarray:
        local_cuts = np.maximum.accumulate(local_cuts)
        return np.digitize(scores, bins=local_cuts, right=False).astype(int)

    def score(local_cuts: np.ndarray) -> tuple[float, float]:
        pred = predict(local_cuts)
        metrics = compute_metrics_bundle(y_true=y_true, y_pred=pred, class_probs=np.eye(5)[pred])
        return float(metrics["qwk"]), float(metrics["mae"])

    best_qwk, best_mae = score(cuts)
    for _ in range(int(passes)):
        improved = False
        for idx in range(4):
            best_local_cut = cuts[idx]
            local_qwk = best_qwk
            local_mae = best_mae
            for value in grid:
                trial = cuts.copy()
                trial[idx] = value
                trial = np.maximum.accumulate(trial)
                trial_qwk, trial_mae = score(trial)
                if (trial_qwk > local_qwk + 1e-8) or (abs(trial_qwk - local_qwk) <= 1e-8 and trial_mae < local_mae):
                    best_local_cut = float(value)
                    local_qwk = float(trial_qwk)
                    local_mae = float(trial_mae)
            if (local_qwk > best_qwk + 1e-8) or (abs(local_qwk - best_qwk) <= 1e-8 and local_mae < best_mae):
                cuts[idx] = best_local_cut
                cuts = np.maximum.accumulate(cuts)
                best_qwk = local_qwk
                best_mae = local_mae
                improved = True
        if not improved:
            break
    return [float(x) for x in np.maximum.accumulate(cuts)]


def apply_expected_cutpoints(scores: np.ndarray, cutpoints: Iterable[float]) -> np.ndarray:
    cuts = np.maximum.accumulate(np.asarray(list(cutpoints), dtype=np.float32))
    return np.digitize(scores, bins=cuts, right=False).astype(int)


def resolve_target_assets(kind: str) -> tuple[Path, Path | None]:
    if kind == "raw":
        return TARGET_RAW_SPLIT_CSV, RAW_TARGET_IMAGE_ROOT
    if kind == "idspae_recon":
        return TARGET_IDSPAE_RECON_SPLIT_CSV, None
    if kind == "ncbt_idspae_recon":
        return TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV, None
    raise ValueError(f"Unsupported target kind: {kind}")


def deduplicate_and_split_raw(
    raw_df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, dict]:
    if "image_hash" not in raw_df.columns:
        raise ValueError("Raw target CSV must contain image_hash for deduplication.")
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError("Split ratios must sum to 1.0.")

    sorted_df = raw_df.sort_values(["image_hash", "image_path"]).reset_index(drop=True)
    original_count = int(len(sorted_df))
    duplicate_rows = sorted_df[sorted_df["image_hash"].duplicated(keep=False)].copy()
    duplicate_hashes = int(duplicate_rows["image_hash"].nunique())
    dedup_df = sorted_df.drop_duplicates(subset="image_hash", keep="first").reset_index(drop=True)

    split_frames = []
    rng = np.random.default_rng(int(seed))
    split_counts_by_class = {}
    for label, group in dedup_df.groupby("kl_grade", sort=True):
        group = group.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        n_total = int(len(group))
        n_val = int(round(n_total * val_ratio))
        n_test = int(round(n_total * test_ratio))
        n_train = int(n_total - n_val - n_test)
        if n_train <= 0 or n_val <= 0 or n_test <= 0:
            raise ValueError(f"Invalid split sizes for label {label}: {n_train}/{n_val}/{n_test}")
        parts = [
            ("train", group.iloc[:n_train].copy()),
            ("val", group.iloc[n_train : n_train + n_val].copy()),
            ("test", group.iloc[n_train + n_val :].copy()),
        ]
        split_counts_by_class[int(label)] = {name: int(len(frame)) for name, frame in parts}
        for split_name, frame in parts:
            frame["split"] = split_name
            split_frames.append(frame)

    split_df = pd.concat(split_frames, ignore_index=True).sort_values(["split", "kl_grade", "image_path"]).reset_index(drop=True)
    audit = {
        "seed": int(seed),
        "original_rows": original_count,
        "deduplicated_rows": int(len(split_df)),
        "removed_duplicate_rows": int(original_count - len(split_df)),
        "duplicate_hashes": duplicate_hashes,
        "duplicate_rows": int(len(duplicate_rows)),
        "deduplicated_label_counts": {int(k): int(v) for k, v in split_df["kl_grade"].value_counts().sort_index().to_dict().items()},
        "deduplicated_split_counts": split_df["split"].value_counts().sort_index().to_dict(),
        "per_class_split_counts": split_counts_by_class,
    }
    return split_df, audit


def prepare_target_files(force_recon: bool = False) -> dict:
    raw_input_df = pd.read_csv(RAW_TARGET_SPLIT_BASE_CSV)
    raw_df, dedupe_audit = deduplicate_and_split_raw(raw_input_df)
    TARGET_RAW_SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(TARGET_RAW_SPLIT_CSV, index=False)

    if force_recon or not TARGET_IDSPAE_RECON_SPLIT_CSV.exists():
        reconstruct_idspae_images(
            config_path=EXP_ROOT / "m3" / "run_idspae_source_a_raw" / "config.yaml",
            checkpoint_path=EXP_ROOT / "m3" / "run_idspae_source_a_raw" / "checkpoints" / "best.pt",
            csv_path=TARGET_RAW_SPLIT_CSV,
            image_root=RAW_TARGET_IMAGE_ROOT,
            output_dir=TARGET_IDSPAE_RECON_ROOT,
        )
        make_idspae_recon_csv(
            input_csv=TARGET_RAW_SPLIT_CSV,
            output_csv=TARGET_IDSPAE_RECON_SPLIT_CSV,
            recon_root=TARGET_IDSPAE_RECON_ROOT,
            image_root=RAW_TARGET_IMAGE_ROOT,
        )

    if force_recon or not TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV.exists():
        reconstruct_ncbt_idspae_images(
            config_path=EXP_ROOT / "m4" / "config_m4_ncbt_idspae_autoencoder.yaml",
            checkpoint_path=EXP_ROOT / "m4" / "run_idspae_source_a_ncbt" / "checkpoints" / "best.pt",
            csv_path=TARGET_RAW_SPLIT_CSV,
            image_root=RAW_TARGET_IMAGE_ROOT,
            output_dir=TARGET_NCBT_IDSPAE_RECON_ROOT,
        )
        make_ncbt_idspae_recon_csv(
            input_csv=TARGET_RAW_SPLIT_CSV,
            output_csv=TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV,
            recon_root=TARGET_NCBT_IDSPAE_RECON_ROOT,
            image_root=RAW_TARGET_IMAGE_ROOT,
        )

    support_summaries = []
    support_pool = pd.read_csv(TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV)
    support_pool = support_pool[support_pool["split"].astype(str).isin(["train", "val"])].copy().reset_index(drop=True)
    SUPPORT_SET_DIR.mkdir(parents=True, exist_ok=True)
    for shot in SUPPORT_SHOTS:
        for seed in SUPPORT_SEEDS:
            rng = np.random.default_rng(int(seed))
            parts = []
            for label, group in support_pool.groupby("kl_grade", sort=True):
                indices = group.index.to_numpy(copy=True)
                rng.shuffle(indices)
                chosen = group.loc[indices[: int(shot)]].copy()
                chosen["split"] = "support"
                chosen["support_shot"] = int(shot)
                chosen["support_seed"] = int(seed)
                parts.append(chosen)
            support_df = pd.concat(parts, ignore_index=True).sort_values(["kl_grade", "original_image_path"]).reset_index(drop=True)
            out_csv = SUPPORT_SET_DIR / f"ncbt_idspae_support_shot{int(shot):02d}_seed{int(seed)}.csv"
            support_df.to_csv(out_csv, index=False)
            support_summaries.append(
                {
                    "shot_per_class": int(shot),
                    "seed": int(seed),
                    "csv": str(out_csv),
                    "counts": support_df["kl_grade"].value_counts().sort_index().to_dict(),
                    "num_samples": int(len(support_df)),
                }
            )

    payload = {
        "target_raw_split_csv": str(TARGET_RAW_SPLIT_CSV),
        "target_idspae_recon_split_csv": str(TARGET_IDSPAE_RECON_SPLIT_CSV),
        "target_ncbt_idspae_recon_split_csv": str(TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV),
        "target_image_root": str(RAW_TARGET_IMAGE_ROOT),
        "image_level_split_only": True,
        "deduplication": dedupe_audit,
        "raw_original_label_counts": raw_input_df["kl_grade"].value_counts().sort_index().to_dict(),
        "raw_split_counts": raw_df["split"].value_counts().sort_index().to_dict(),
        "raw_label_counts": raw_df["kl_grade"].value_counts().sort_index().to_dict(),
        "support_sets": support_summaries,
    }
    _save_json(ROOT / "target_split_audit.json", payload)
    return payload


def run_zero_shot_stage(spec: ZeroShotSpec) -> dict:
    stage_dir = ROOT / spec.stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(spec.config)
    target_csv, image_root = resolve_target_assets(spec.target_kind)
    work_cfg = clone_cfg(cfg)
    work_cfg["data"]["csv"] = str(target_csv)
    work_cfg["data"]["image_root"] = None if image_root is None else str(image_root)
    work_cfg.setdefault("evaluation", {})["save_error_cases"] = False
    work_cfg.setdefault("evaluation", {})["tta"] = 1

    source_metrics = _load_json(spec.source_metrics_path)
    out_dir = stage_dir / "target_eval" / "tta_1"
    preset_cutpoints = None
    if spec.custom_cutpoints is not None:
        preset_cutpoints = [float(x) for x in spec.custom_cutpoints]
    elif spec.cutpoints_json is not None:
        preset_cutpoints = _load_json(spec.cutpoints_json)["cutpoints"]

    eval_result = evaluate_once(
        cfg=work_cfg,
        checkpoint=spec.checkpoint,
        split="test",
        out_dir=out_dir,
        tta_count=1,
        use_ema=True,
        tune_cutpoints=False,
        preset_cutpoints=preset_cutpoints,
    )
    metrics_path = Path(eval_result["metrics_path"])
    pred_path = Path(eval_result["predictions_path"])
    target_metrics = _load_json(metrics_path)
    pred_df = pd.read_csv(pred_path)
    probs = pred_df[[f"prob_KL{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    y_true = pred_df["y_true"].to_numpy(dtype=int)
    y_pred = pred_df["y_pred"].to_numpy(dtype=int)
    target_metrics["ece"] = _ece(y_true, probs)
    target_metrics["brier"] = _brier(y_true, probs)
    target_metrics["nll"] = _nll(y_true, probs)
    _save_json(metrics_path, target_metrics)
    ci_payload = _image_bootstrap_ci(y_true=y_true, y_pred=y_pred, probs=probs)
    ci_path = out_dir / "test_image_bootstrap_ci.json"
    _save_json(ci_path, ci_payload)

    summary = {
        "stage": spec.label,
        "group": spec.group,
        "description": spec.description,
        "status": "completed",
        "config": str(spec.config),
        "checkpoint": str(spec.checkpoint),
        "target_csv": str(target_csv),
        "target_image_root": None if image_root is None else str(image_root),
        "source_val_cutpoints": None if spec.cutpoints_json is None else str(spec.cutpoints_json),
        "custom_cutpoints": None if spec.custom_cutpoints is None else [float(x) for x in spec.custom_cutpoints],
        "source_test_metrics_path": str(spec.source_metrics_path),
        "source_test_metrics": source_metrics,
        "target_test_metrics_path": str(metrics_path),
        "target_test_predictions_path": str(pred_path),
        "target_test_bootstrap_ci_path": str(ci_path),
        "target_test_metrics": target_metrics,
    }
    _save_json(stage_dir / "stage_summary.json", summary)
    lines = [
        f"# {spec.label}",
        "",
        f"- 分组：{spec.group}",
        f"- 定义：{spec.description}",
        f"- 目标域 CSV：`{target_csv}`",
        f"- 目标域结果：`QWK={_format_metric(target_metrics.get('qwk'))}`，`Macro-F1={_format_metric(target_metrics.get('macro_f1'))}`，`MAE={_format_metric(target_metrics.get('mae'))}`，`AUC={_format_metric(target_metrics.get('ovr_macro_auc'))}`",
    ]
    (stage_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def package_m0() -> dict:
    stage_dir = ROOT / "m0"
    stage_dir.mkdir(parents=True, exist_ok=True)
    source_metrics_path = EXP_ROOT / "m0" / "run_kl_fusenet_source_a_intensity_zscore" / "eval_test_tuned" / "test_metrics.json"
    summary = {
        "stage": "M0",
        "group": "Protocol A",
        "description": "source-domain sanity check",
        "status": "completed",
        "source_test_metrics_path": str(source_metrics_path),
        "source_test_metrics": _load_json(source_metrics_path),
        "checkpoint": str(EXP_ROOT / "m0" / "run_kl_fusenet_source_a_intensity_zscore" / "checkpoints" / "best.pt"),
    }
    _save_json(stage_dir / "stage_summary.json", summary)
    (stage_dir / "README.md").write_text(
        "# M0\n\n- 作用：源域训练流程与内部测试基线打包。\n",
        encoding="utf-8",
    )
    return summary


def freeze_all(model: torch.nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def unfreeze_heads(model: torch.nn.Module) -> None:
    base = unwrap_model(model)
    modules = [
        getattr(base, "global_pool", None),
        getattr(base, "local_pool", None),
        getattr(base, "global_input_adapter", None),
        getattr(base, "local_input_adapter", None),
        getattr(base, "branch_projectors", None),
        getattr(base, "fusion_layers", None),
        getattr(base, "ordinal_head", None),
        getattr(base, "ld_head", None),
        getattr(base, "binary_head", None),
        getattr(base, "region_ordinal_head", None),
        getattr(base, "domain_head", None),
    ]
    for module in modules:
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad = True


def unfreeze_last_backbone_block(model: torch.nn.Module) -> None:
    base = unwrap_model(model)
    for attr in ("global_encoder", "local_encoder"):
        module = getattr(base, attr, None)
        if module is None:
            continue
        try:
            last_block = module[-1]
        except Exception:  # pragma: no cover - defensive
            continue
        for parameter in last_block.parameters():
            parameter.requires_grad = True


def build_trainable_optimizer(model: torch.nn.Module, backbone_lr: float, head_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    backbone_params = []
    head_params = []
    for name, parameter in unwrap_model(model).named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("global_encoder.") or name.startswith("local_encoder."):
            backbone_params.append(parameter)
        else:
            head_params.append(parameter)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": float(backbone_lr), "weight_decay": float(weight_decay), "name": "backbone"})
    if head_params:
        groups.append({"params": head_params, "lr": float(head_lr), "weight_decay": float(weight_decay), "name": "heads"})
    if not groups:
        raise ValueError("No trainable parameters remain after freezing.")
    return AdamW(groups)


def train_support_model(
    cfg: dict,
    checkpoint: Path,
    support_csv: Path,
    mode: str,
    source_cutpoints: Iterable[float],
    run_dir: Path,
    epochs: int,
    seed: int,
) -> dict:
    seed_everything(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_stage_model(cfg, checkpoint, device)
    criterion = KLFuseNetOrdinalOnlyLoss().to(device)
    freeze_all(model)
    unfreeze_heads(model)
    if mode == "selective_last_block":
        unfreeze_last_backbone_block(model)
    optimizer = build_trainable_optimizer(
        model=model,
        backbone_lr=5.0e-6 if mode == "selective_last_block" else 0.0,
        head_lr=5.0e-5,
        weight_decay=1.0e-4,
    )
    train_dataset = build_dataset(cfg, support_csv, split="support", mode="train", image_root=None)
    eval_dataset = build_dataset(cfg, support_csv, split="support", mode="eval", image_root=None)
    train_loader = make_loader(train_dataset, batch_size=len(train_dataset), shuffle=True, seed=seed, num_workers=0)
    amp_enabled = device.type == "cuda"

    history = []
    best_state = copy.deepcopy(unwrap_model(model).state_dict())
    best_qwk = -float("inf")
    best_loss = float("inf")

    for epoch in range(1, int(epochs) + 1):
        model.train(True)
        epoch_loss = 0.0
        epoch_count = 0
        for raw_batch in train_loader:
            batch = move_batch_to_device(dict(raw_batch), device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = forward_model(model, cfg, batch)
                loss, _ = criterion(outputs, batch["label"], batch=batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) * int(batch["label"].shape[0])
            epoch_count += int(batch["label"].shape[0])

        support_collected = collect_predictions(
            model=model,
            cfg=cfg,
            dataset=eval_dataset,
            device=device,
            cutpoints=source_cutpoints,
            batch_size=len(eval_dataset),
            num_workers=0,
            seed=seed,
        )
        support_metrics = compute_metrics_bundle(
            y_true=support_collected["y_true"],
            y_pred=support_collected["y_pred"],
            class_probs=support_collected["class_probs"],
            expected_kl=support_collected["expected_kl"],
        )
        avg_loss = float(epoch_loss / max(epoch_count, 1))
        history.append(
            {
                "epoch": int(epoch),
                "support_loss": avg_loss,
                "support_qwk": float(support_metrics.get("qwk")),
                "support_macro_f1": float(support_metrics.get("macro_f1")),
                "support_mae": float(support_metrics.get("mae")),
            }
        )
        qwk = float(support_metrics.get("qwk"))
        if (qwk > best_qwk + 1e-8) or (abs(qwk - best_qwk) <= 1e-8 and avg_loss < best_loss):
            best_qwk = qwk
            best_loss = avg_loss
            best_state = copy.deepcopy(unwrap_model(model).state_dict())

    unwrap_model(model).load_state_dict(best_state, strict=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state}, run_dir / "best.pt")
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "support_loss", "support_qwk", "support_macro_f1", "support_mae"])
        writer.writeheader()
        writer.writerows(history)
    return {"model": model, "history": history}


def make_support_result_row(
    stage: str,
    shot: int,
    seed: int,
    support_csv: Path,
    support_metrics: dict,
    test_metrics: dict,
    c0_qwk: float,
    artifact_dir: Path,
) -> dict:
    support_count = int(pd.read_csv(support_csv).shape[0])
    return {
        "stage": stage,
        "shot_per_class": int(shot),
        "seed": int(seed),
        "support_count": support_count,
        "support_csv": str(support_csv),
        "support_qwk": support_metrics.get("qwk"),
        "support_macro_f1": support_metrics.get("macro_f1"),
        "support_mae": support_metrics.get("mae"),
        "test_accuracy": test_metrics.get("accuracy"),
        "test_macro_f1": test_metrics.get("macro_f1"),
        "test_qwk": test_metrics.get("qwk"),
        "test_mae": test_metrics.get("mae"),
        "test_adjacent_error_ratio": test_metrics.get("adjacent_error_ratio"),
        "test_ovr_macro_auc": test_metrics.get("ovr_macro_auc"),
        "test_ece": test_metrics.get("ece"),
        "support_efficiency_qwk_per_label": None if c0_qwk is None else float((float(test_metrics.get("qwk")) - float(c0_qwk)) / max(support_count, 1)),
        "overfit_gap_qwk": float(support_metrics.get("qwk")) - float(test_metrics.get("qwk")),
        "artifact_dir": str(artifact_dir),
    }


def run_c_protocol_for_support(
    shot: int,
    seed: int,
    c0_metrics: dict,
) -> list[dict]:
    stage_rows: list[dict] = []
    support_csv = SUPPORT_SET_DIR / f"ncbt_idspae_support_shot{int(shot):02d}_seed{int(seed)}.csv"
    if not support_csv.exists():
        raise FileNotFoundError(support_csv)

    spec = next(item for item in ZERO_SHOT_SPECS if item.label == "M9")
    cfg = load_config(spec.config)
    source_cutpoints = _load_json(spec.cutpoints_json)["cutpoints"] if spec.cutpoints_json is not None else [0.5, 0.5, 0.5, 0.5]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dataset = build_dataset(cfg, TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV, split="test", mode="eval", image_root=None)
    support_eval_dataset = build_dataset(cfg, support_csv, split="support", mode="eval", image_root=None)

    # C1: cutpoint-only
    base_model = load_stage_model(cfg, spec.checkpoint, device)
    support_base = collect_predictions(base_model, cfg, support_eval_dataset, device, source_cutpoints, batch_size=len(support_eval_dataset), num_workers=0, seed=seed)
    c1_cutpoints = tune_ordinal_cutpoints(support_base["ordinal_logits"], support_base["y_true"])
    support_c1 = collect_predictions(base_model, cfg, support_eval_dataset, device, c1_cutpoints, batch_size=len(support_eval_dataset), num_workers=0, seed=seed)
    test_c1 = collect_predictions(base_model, cfg, test_dataset, device, c1_cutpoints, batch_size=64, num_workers=0, seed=seed)
    c1_support_metrics = compute_metrics_bundle(support_c1["y_true"], support_c1["y_pred"], support_c1["class_probs"], support_c1["expected_kl"])
    c1_test_metrics = compute_metrics_bundle(test_c1["y_true"], test_c1["y_pred"], test_c1["class_probs"], test_c1["expected_kl"])
    c1_dir = ROOT / "c1" / f"shot{int(shot):02d}" / f"seed{int(seed)}"
    c1_support_paths = save_prediction_bundle(c1_dir / "support_eval", "support", support_c1, c1_support_metrics, cutpoints=c1_cutpoints, bootstrap=False)
    c1_test_paths = save_prediction_bundle(c1_dir / "test_eval", "test", test_c1, c1_test_metrics, cutpoints=c1_cutpoints, bootstrap=True)
    c1_summary = {
        "stage": "C1",
        "description": "cutpoint-only calibration",
        "shot_per_class": int(shot),
        "seed": int(seed),
        "support_csv": str(support_csv),
        "cutpoints": [float(x) for x in c1_cutpoints],
        "support_metrics": c1_support_metrics,
        "test_metrics": c1_test_metrics,
        "support_artifacts": c1_support_paths,
        "test_artifacts": c1_test_paths,
    }
    _save_json(c1_dir / "stage_summary.json", c1_summary)
    stage_rows.append(make_support_result_row("C1", shot, seed, support_csv, c1_support_metrics, c1_test_metrics, float(c0_metrics["qwk"]), c1_dir))

    # C2: head-only
    c2_dir = ROOT / "c2" / f"shot{int(shot):02d}" / f"seed{int(seed)}"
    c2_train = train_support_model(cfg, spec.checkpoint, support_csv, "head_only", source_cutpoints, c2_dir / "run", epochs=20, seed=seed)
    c2_model = c2_train["model"]
    c2_support = collect_predictions(c2_model, cfg, support_eval_dataset, device, source_cutpoints, batch_size=len(support_eval_dataset), num_workers=0, seed=seed)
    c2_test = collect_predictions(c2_model, cfg, test_dataset, device, source_cutpoints, batch_size=64, num_workers=0, seed=seed)
    c2_support_metrics = compute_metrics_bundle(c2_support["y_true"], c2_support["y_pred"], c2_support["class_probs"], c2_support["expected_kl"])
    c2_test_metrics = compute_metrics_bundle(c2_test["y_true"], c2_test["y_pred"], c2_test["class_probs"], c2_test["expected_kl"])
    c2_support_paths = save_prediction_bundle(c2_dir / "support_eval", "support", c2_support, c2_support_metrics, cutpoints=source_cutpoints, bootstrap=False)
    c2_test_paths = save_prediction_bundle(c2_dir / "test_eval", "test", c2_test, c2_test_metrics, cutpoints=source_cutpoints, bootstrap=True)
    c2_summary = {
        "stage": "C2",
        "description": "head-only recalibration",
        "shot_per_class": int(shot),
        "seed": int(seed),
        "support_csv": str(support_csv),
        "source_cutpoints": [float(x) for x in source_cutpoints],
        "support_metrics": c2_support_metrics,
        "test_metrics": c2_test_metrics,
        "history": c2_train["history"],
        "support_artifacts": c2_support_paths,
        "test_artifacts": c2_test_paths,
    }
    _save_json(c2_dir / "stage_summary.json", c2_summary)
    stage_rows.append(make_support_result_row("C2", shot, seed, support_csv, c2_support_metrics, c2_test_metrics, float(c0_metrics["qwk"]), c2_dir))

    # C3: prototype recentering + expected-KL cutpoints
    support_features = F.normalize(torch.tensor(support_base["features"], dtype=torch.float32), p=2, dim=1).numpy()
    test_base = collect_predictions(base_model, cfg, test_dataset, device, source_cutpoints, batch_size=64, num_workers=0, seed=seed)
    test_features = F.normalize(torch.tensor(test_base["features"], dtype=torch.float32), p=2, dim=1).numpy()
    support_labels = support_base["y_true"].astype(int)
    support_probs = support_base["class_probs"].astype(np.float64)
    test_probs = test_base["class_probs"].astype(np.float64)

    def build_prototypes(features_np: np.ndarray, labels_np: np.ndarray) -> np.ndarray:
        protos = []
        for cls in range(5):
            feats = features_np[labels_np == cls]
            proto = feats.mean(axis=0)
            proto = proto / max(np.linalg.norm(proto), 1e-12)
            protos.append(proto)
        return np.stack(protos, axis=0)

    def prototype_probs(features_np: np.ndarray, protos_np: np.ndarray, temperature: float) -> np.ndarray:
        sims = features_np @ protos_np.T
        sims = sims / max(float(temperature), 1e-6)
        sims = sims - sims.max(axis=1, keepdims=True)
        probs = np.exp(sims)
        probs = probs / probs.sum(axis=1, keepdims=True).clip(min=1e-12)
        return probs

    prototypes_np = build_prototypes(support_features, support_labels)
    best_bundle = None
    for alpha in (0.25, 0.5, 0.75):
        for temperature in (0.05, 0.10, 0.20):
            support_proto_probs = prototype_probs(support_features, prototypes_np, temperature)
            blended_support_probs = (1.0 - alpha) * support_probs + alpha * support_proto_probs
            blended_support_probs = blended_support_probs / blended_support_probs.sum(axis=1, keepdims=True).clip(min=1e-12)
            support_scores = (blended_support_probs * np.arange(5, dtype=np.float64).reshape(1, -1)).sum(axis=1)
            tuned_score_cuts = tune_expected_cutpoints(support_scores, support_labels)
            tuned_support_pred = apply_expected_cutpoints(support_scores, tuned_score_cuts)
            tuned_support_metrics = compute_metrics_bundle(
                y_true=support_labels,
                y_pred=tuned_support_pred,
                class_probs=blended_support_probs,
                expected_kl=support_scores,
                extra={
                    "prototype_alpha": float(alpha),
                    "prototype_temperature": float(temperature),
                    "expected_cutpoints": [float(x) for x in tuned_score_cuts],
                },
            )
            rank = (
                float(tuned_support_metrics["qwk"]),
                -float(tuned_support_metrics["mae"]),
                float(tuned_support_metrics["macro_f1"]),
            )
            if best_bundle is None or rank > best_bundle["rank"]:
                best_bundle = {
                    "rank": rank,
                    "alpha": float(alpha),
                    "temperature": float(temperature),
                    "cutpoints": [float(x) for x in tuned_score_cuts],
                    "support_probs": blended_support_probs,
                    "support_scores": support_scores,
                    "support_pred": tuned_support_pred,
                    "support_metrics": tuned_support_metrics,
                }
    assert best_bundle is not None
    test_proto_probs = prototype_probs(test_features, prototypes_np, best_bundle["temperature"])
    blended_test_probs = (1.0 - best_bundle["alpha"]) * test_probs + best_bundle["alpha"] * test_proto_probs
    blended_test_probs = blended_test_probs / blended_test_probs.sum(axis=1, keepdims=True).clip(min=1e-12)
    blended_test_scores = (blended_test_probs * np.arange(5, dtype=np.float64).reshape(1, -1)).sum(axis=1)
    blended_test_pred = apply_expected_cutpoints(blended_test_scores, best_bundle["cutpoints"])
    c3_support_metrics = best_bundle["support_metrics"]
    c3_test_metrics = compute_metrics_bundle(
        y_true=test_base["y_true"],
        y_pred=blended_test_pred,
        class_probs=blended_test_probs,
        expected_kl=blended_test_scores,
        extra={
            "prototype_alpha": best_bundle["alpha"],
            "prototype_temperature": best_bundle["temperature"],
            "expected_cutpoints": best_bundle["cutpoints"],
        },
    )
    c3_dir = ROOT / "c3" / f"shot{int(shot):02d}" / f"seed{int(seed)}"
    c3_support_collected = {
        **support_base,
        "y_pred": best_bundle["support_pred"],
        "class_probs": best_bundle["support_probs"],
        "expected_kl": best_bundle["support_scores"],
        "binary_prob": best_bundle["support_probs"][:, 2:].sum(axis=1),
    }
    c3_test_collected = {
        **test_base,
        "y_pred": blended_test_pred,
        "class_probs": blended_test_probs,
        "expected_kl": blended_test_scores,
        "binary_prob": blended_test_probs[:, 2:].sum(axis=1),
    }
    c3_support_paths = save_prediction_bundle(c3_dir / "support_eval", "support", c3_support_collected, c3_support_metrics, cutpoints=best_bundle["cutpoints"], bootstrap=False)
    c3_test_paths = save_prediction_bundle(c3_dir / "test_eval", "test", c3_test_collected, c3_test_metrics, cutpoints=best_bundle["cutpoints"], bootstrap=True)
    c3_summary = {
        "stage": "C3",
        "description": "prototype recentering + expected-KL cutpoint tuning",
        "shot_per_class": int(shot),
        "seed": int(seed),
        "support_csv": str(support_csv),
        "prototype_alpha": best_bundle["alpha"],
        "prototype_temperature": best_bundle["temperature"],
        "expected_cutpoints": best_bundle["cutpoints"],
        "support_metrics": c3_support_metrics,
        "test_metrics": c3_test_metrics,
        "support_artifacts": c3_support_paths,
        "test_artifacts": c3_test_paths,
    }
    _save_json(c3_dir / "stage_summary.json", c3_summary)
    stage_rows.append(make_support_result_row("C3", shot, seed, support_csv, c3_support_metrics, c3_test_metrics, float(c0_metrics["qwk"]), c3_dir))

    # C4: selective fine-tuning
    c4_dir = ROOT / "c4" / f"shot{int(shot):02d}" / f"seed{int(seed)}"
    c4_train = train_support_model(cfg, spec.checkpoint, support_csv, "selective_last_block", source_cutpoints, c4_dir / "run", epochs=20, seed=seed)
    c4_model = c4_train["model"]
    c4_support = collect_predictions(c4_model, cfg, support_eval_dataset, device, source_cutpoints, batch_size=len(support_eval_dataset), num_workers=0, seed=seed)
    c4_test = collect_predictions(c4_model, cfg, test_dataset, device, source_cutpoints, batch_size=64, num_workers=0, seed=seed)
    c4_support_metrics = compute_metrics_bundle(c4_support["y_true"], c4_support["y_pred"], c4_support["class_probs"], c4_support["expected_kl"])
    c4_test_metrics = compute_metrics_bundle(c4_test["y_true"], c4_test["y_pred"], c4_test["class_probs"], c4_test["expected_kl"])
    c4_support_paths = save_prediction_bundle(c4_dir / "support_eval", "support", c4_support, c4_support_metrics, cutpoints=source_cutpoints, bootstrap=False)
    c4_test_paths = save_prediction_bundle(c4_dir / "test_eval", "test", c4_test, c4_test_metrics, cutpoints=source_cutpoints, bootstrap=True)
    c4_summary = {
        "stage": "C4",
        "description": "last-block + head selective fine-tuning",
        "shot_per_class": int(shot),
        "seed": int(seed),
        "support_csv": str(support_csv),
        "source_cutpoints": [float(x) for x in source_cutpoints],
        "support_metrics": c4_support_metrics,
        "test_metrics": c4_test_metrics,
        "history": c4_train["history"],
        "support_artifacts": c4_support_paths,
        "test_artifacts": c4_test_paths,
    }
    _save_json(c4_dir / "stage_summary.json", c4_summary)
    stage_rows.append(make_support_result_row("C4", shot, seed, support_csv, c4_support_metrics, c4_test_metrics, float(c0_metrics["qwk"]), c4_dir))

    return stage_rows


def run_protocol_c() -> dict:
    m9_summary_path = ROOT / "m9" / "stage_summary.json"
    if not m9_summary_path.exists():
        raise FileNotFoundError("M9 zero-shot results are required before Protocol C.")
    m9_summary = _load_json(m9_summary_path)
    c0_dir = ROOT / "c0"
    c0_dir.mkdir(parents=True, exist_ok=True)
    c0_summary = {
        "stage": "C0",
        "description": "M9 direct start point without target updates",
        "status": "completed",
        "source_stage": "M9",
        "target_test_metrics": m9_summary["target_test_metrics"],
        "target_test_metrics_path": m9_summary["target_test_metrics_path"],
        "target_test_predictions_path": m9_summary["target_test_predictions_path"],
        "target_test_bootstrap_ci_path": m9_summary["target_test_bootstrap_ci_path"],
    }
    _save_json(c0_dir / "stage_summary.json", c0_summary)

    rows = []
    for shot in SUPPORT_SHOTS:
        for seed in SUPPORT_SEEDS:
            rows.extend(run_c_protocol_for_support(shot=shot, seed=seed, c0_metrics=m9_summary["target_test_metrics"]))
    protocol_c_df = pd.DataFrame(rows).sort_values(["stage", "shot_per_class", "seed"]).reset_index(drop=True)
    protocol_c_df.to_csv(PROTOCOL_C_TABLE, index=False)

    grouped = (
        protocol_c_df.groupby(["stage", "shot_per_class"], as_index=False)
        .agg(
            test_qwk_mean=("test_qwk", "mean"),
            test_qwk_std=("test_qwk", "std"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
            support_efficiency_mean=("support_efficiency_qwk_per_label", "mean"),
            overfit_gap_mean=("overfit_gap_qwk", "mean"),
        )
        .sort_values(["shot_per_class", "stage"])
        .reset_index(drop=True)
    )
    grouped.to_csv(PROTOCOL_C_MEAN_TABLE, index=False)
    return {
        "c0": c0_summary,
        "rows": rows,
        "aggregate_table": str(PROTOCOL_C_MEAN_TABLE),
    }


def build_summary() -> dict:
    stage_summaries = {}
    for stage_name in ["m0"] + [spec.stage for spec in ZERO_SHOT_SPECS]:
        summary_path = ROOT / stage_name / "stage_summary.json"
        if summary_path.exists():
            stage_summaries[stage_name] = _load_json(summary_path)

    rows = []
    for spec in ZERO_SHOT_SPECS:
        stage_name = spec.stage
        if stage_name not in stage_summaries:
            continue
        metrics = stage_summaries[stage_name]["target_test_metrics"]
        rows.append(
            {
                "stage": stage_summaries[stage_name]["stage"],
                "group": stage_summaries[stage_name]["group"],
                "description": stage_summaries[stage_name]["description"],
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "qwk": metrics.get("qwk"),
                "mae": metrics.get("mae"),
                "adjacent_error_ratio": metrics.get("adjacent_error_ratio"),
                "severe_error_ratio": metrics.get("severe_error_ratio"),
                "ovr_macro_auc": metrics.get("ovr_macro_auc"),
                "ece": metrics.get("ece"),
            }
        )
    if rows:
        pd.DataFrame(rows).to_csv(PROTOCOL_AB_TABLE, index=False)

    protocol_c = {}
    if PROTOCOL_C_TABLE.exists():
        protocol_c["main_table"] = str(PROTOCOL_C_TABLE)
    if PROTOCOL_C_MEAN_TABLE.exists():
        protocol_c["mean_table"] = str(PROTOCOL_C_MEAN_TABLE)

    payload = {
        "target_split_audit": str(ROOT / "target_split_audit.json"),
        "protocol_ab_main_table": str(PROTOCOL_AB_TABLE) if PROTOCOL_AB_TABLE.exists() else None,
        "protocol_c": protocol_c,
        "stages": stage_summaries,
    }
    _save_json(SUMMARY_JSON, payload)
    write_audit(payload)
    write_readme(payload)
    return payload


def write_audit(payload: dict) -> None:
    split_audit = _load_json(ROOT / "target_split_audit.json") if (ROOT / "target_split_audit.json").exists() else {}
    dedupe = split_audit.get("deduplication", {})
    audit = {
        "experiment": "D2 DigitalKnee target-domain protocol",
        "target_domain": "Digital Knee X-ray Images / source_B",
        "image_level_only": True,
        "raw_target_csv": str(TARGET_RAW_SPLIT_CSV),
        "idspae_target_csv": str(TARGET_IDSPAE_RECON_SPLIT_CSV),
        "ncbt_idspae_target_csv": str(TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV),
        "support_shots": list(SUPPORT_SHOTS),
        "support_seeds": list(SUPPORT_SEEDS),
        "duplicate_hashes": dedupe.get("duplicate_hashes"),
        "removed_duplicate_rows": dedupe.get("removed_duplicate_rows"),
        "notes": [
            "无患者级元数据，当前全部结果按分层图像级协议解释。",
            "已先按 image_hash 去重，再做固定随机种子的分层图像级切分。",
            "Protocol A/B 复用既有源域 checkpoint，仅更换目标域评估数据。",
            "M4/M8/M9 与 Protocol C 全部基于 target raw -> NCBT -> IDSP-AE -> recon 的目标域输入链。",
            "Protocol C 以 M9 为统一起点，support 仅来自 target train+val pool，target-test 固定不参与选模。",
            "C3 实际实现为 support 原型中心概率融合加 expected-KL 阈值搜索。",
        ],
        "summary_json": str(SUMMARY_JSON),
    }
    _save_json(AUDIT_JSON, audit)


def write_readme(payload: dict) -> None:
    lines = [
        "# D2 Digital Knee Target Experiments",
        "",
        "- 目标域：`Digital Knee X-ray Images`（当前以 `source_B` 本地目录为准）。",
        "- 当前协议：先按 `image_hash` 去重，再做分层图像级 `train/val/test`，不声称病例级无泄漏。",
        f"- 原始 split：`{TARGET_RAW_SPLIT_CSV}`",
        f"- raw->IDSP-AE recon split：`{TARGET_IDSPAE_RECON_SPLIT_CSV}`",
        f"- raw->NCBT->IDSP-AE recon split：`{TARGET_NCBT_IDSPAE_RECON_SPLIT_CSV}`",
        "",
        "## Protocol A / B 主结果",
        "",
        "| 阶段 | 分组 | QWK | Macro-F1 | MAE | Adj.Err | AUC | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if PROTOCOL_AB_TABLE.exists():
        ab_df = pd.read_csv(PROTOCOL_AB_TABLE)
        for row in ab_df.itertuples(index=False):
            lines.append(
                f"| {row.stage} | {row.group} | `{_format_metric(row.qwk)}` | `{_format_metric(row.macro_f1)}` | `{_format_metric(row.mae)}` | `{_format_metric(row.adjacent_error_ratio)}` | `{_format_metric(row.ovr_macro_auc)}` | `{_format_metric(row.ece)}` |"
            )

    lines.extend(
        [
            "",
            "## Protocol C 均值结果",
            "",
            "| 阶段 | shot/class | QWK mean | QWK std | Macro-F1 mean | MAE mean | support efficiency | overfit gap |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if PROTOCOL_C_MEAN_TABLE.exists():
        mean_df = pd.read_csv(PROTOCOL_C_MEAN_TABLE)
        for row in mean_df.itertuples(index=False):
            lines.append(
                f"| {row.stage} | `{int(row.shot_per_class)}` | `{_format_metric(row.test_qwk_mean)}` | `{_format_metric(row.test_qwk_std)}` | `{_format_metric(row.test_macro_f1_mean)}` | `{_format_metric(row.test_mae_mean)}` | `{_format_metric(row.support_efficiency_mean)}` | `{_format_metric(row.overfit_gap_mean)}` |"
            )

    lines.extend(
        [
            "",
            "## 当前结论",
            "",
        ]
    )
    if PROTOCOL_AB_TABLE.exists():
        ab_df = pd.read_csv(PROTOCOL_AB_TABLE)
        best_ab = ab_df.sort_values(["qwk", "macro_f1", "ovr_macro_auc"], ascending=False).iloc[0]
        m1_row = ab_df.loc[ab_df["stage"] == "M1"].iloc[0]
        m4_row = ab_df.loc[ab_df["stage"] == "M4"].iloc[0]
        m6_row = ab_df.loc[ab_df["stage"] == "M6"].iloc[0]
        m7_row = ab_df.loc[ab_df["stage"] == "M7"].iloc[0]
        m9_row = ab_df.loc[ab_df["stage"] == "M9"].iloc[0]
        lines.extend(
            [
                f"- `Protocol A/B` 当前 `QWK` 最优是 `{best_ab.stage}`，`QWK={_format_metric(best_ab.qwk)}`，`MAE={_format_metric(best_ab.mae)}`。",
                f"- 创新 1：`M4` 相比 `M1` 明显更好（`QWK +{float(m4_row.qwk) - float(m1_row.qwk):.4f}`，`MAE {float(m4_row.mae) - float(m1_row.mae):.4f}`），但没有超过 `M2`。",
                f"- 创新 2：`M7` 高于 `M5`，但没有超过 `M6`；`M9` 也没有超过当前最强零样本对照。",
            ]
        )
    if PROTOCOL_C_MEAN_TABLE.exists() and PROTOCOL_AB_TABLE.exists():
        mean_df = pd.read_csv(PROTOCOL_C_MEAN_TABLE)
        c0_qwk = float(pd.read_csv(PROTOCOL_AB_TABLE).loc[lambda df: df["stage"] == "M9", "qwk"].iloc[0])
        best_c = mean_df.sort_values(["test_qwk_mean", "test_macro_f1_mean"], ascending=False).iloc[0]
        lines.extend(
            [
                f"- 创新 3：当前均值最优是 `{best_c.stage}` `shot={int(best_c.shot_per_class)}`，`QWK={_format_metric(best_c.test_qwk_mean)}`，相对 `C0=M9` 提升 `{float(best_c.test_qwk_mean) - c0_qwk:+.4f}`。",
                f"- `C3` 是当前最值得保留的目标域少样本版本，但 `overfit gap` 也明显高于 `C1`，写作时要同时报告收益和风险。",
            ]
        )

    lines.extend(
        [
            "",
            "## 结果口径",
            "",
            "- `M4 > M1` 用于判断创新 1 是否成立。",
            "- `M7 > M5/M6`、`M9 > M4/M7/M8` 用于判断创新 2 是否成立及是否与创新 1 互补。",
            "- `C1/C3` 相对 `C0` 的提升用于判断创新 3 是否值得保留为主线。",
            "- `support efficiency` 定义为 `Delta-QWK / support_count`。",
            "- `overfit gap` 定义为 `support_qwk - test_qwk`。",
            "",
            f"- Protocol A/B 主表：`{PROTOCOL_AB_TABLE}`",
            f"- Protocol C 主表：`{PROTOCOL_C_TABLE}`" if PROTOCOL_C_TABLE.exists() else "- Protocol C 主表：`-`",
            f"- Protocol C 均值表：`{PROTOCOL_C_MEAN_TABLE}`" if PROTOCOL_C_MEAN_TABLE.exists() else "- Protocol C 均值表：`-`",
            f"- 汇总 JSON：`{SUMMARY_JSON}`",
            f"- 审计：`{AUDIT_JSON}`",
        ]
    )
    README_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run D2 Digital Knee target-domain experiments.")
    parser.add_argument("--stage", choices=["prepare", "zero-shot", "protocol-c", "summary", "all"], default="all")
    parser.add_argument("--force-recon", action="store_true")
    args = parser.parse_args()

    if args.stage == "prepare":
        prepare_target_files(force_recon=args.force_recon)
        build_summary()
        return

    prepare_target_files(force_recon=args.force_recon)

    if args.stage in {"zero-shot", "all"}:
        package_m0()
        for spec in ZERO_SHOT_SPECS:
            run_zero_shot_stage(spec)

    if args.stage in {"protocol-c", "all"}:
        run_protocol_c()

    build_summary()


if __name__ == "__main__":
    main()
