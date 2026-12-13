"""Recalculate a dev metric from saved predictions and exported training labels."""

import csv
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from audit_experiments import claimed_auc, page, read_journal
from ml_metrics import BINARY_TARGETS, binary_label, prediction_value, read_column, roc_auc, sha256

DEV_TARGETS = Path("workspace/train.csv")


@dataclass(frozen=True)
class Metric:
    parse_target: Callable
    compute: Callable
    undefined_reason: str


METRICS = {"roc_auc": Metric(binary_label, roc_auc, "ROC-AUC requires both classes")}


@dataclass(frozen=True)
class ScoreSpec:
    experiment_id: str
    predictions: Path | None
    target_column: str | None = None
    id_column: str = "id"
    prediction_column: str | None = None
    prediction_type: str = "probability"
    metric: str = "roc_auc"
    assume_row_order: bool = False
    folds: Path | None = None
    limit: int = 20
    offset: int = 0


def workspace_file(run, relative):
    root = run / "workspace"
    if relative.is_absolute() or relative.parts[:1] != ("workspace",) or ".." in relative.parts:
        raise ValueError(f"{relative}: expected a path relative to the run under workspace/")
    resolved = (run / relative).resolve()
    if root.is_symlink() or not resolved.is_relative_to(root):
        raise ValueError(f"{relative}: path escapes the exported workspace")
    if not resolved.is_file():
        raise FileNotFoundError(f"{relative}: file unavailable")
    return resolved


def task_target(run):
    summary = run / "summary.json"
    if summary.is_file():
        document = json.loads(summary.read_text(encoding="utf-8"))
        task = document.get("task") if isinstance(document, dict) else None
        if isinstance(task, str):
            return BINARY_TARGETS.get(task)
    return None


def artifact(path, relative):
    return {"source": str(relative), "sha256": sha256(path)}


def read_npy(path, expected_rows, probability):
    import numpy as np

    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("Expected a numeric .npy file")
    array = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=10000)
    if array.ndim != 1 or array.dtype.kind not in "fiu":
        raise ValueError("Expected a one-dimensional array of real prediction scores")
    if len(array) == expected_rows:
        if not np.isfinite(array).all():
            raise ValueError("Predictions contain NaN or Inf")
        if probability and ((array < 0).any() or (array > 1).any()):
            raise ValueError("Probability is outside [0, 1]")
    return array


def fold_label(value):
    if not value.strip():
        raise ValueError("Expected a non-empty fold label")
    return value


def score_folds(run, spec, metric, labels, scores, conditional):
    path = workspace_file(run, spec.folds)
    assignments = read_column(path, spec.id_column, "fold", fold_label)
    result = {"artifact": artifact(path, spec.folds)}
    if assignments.keys() != labels.keys():
        return {
            **result,
            "status": "fail",
            "reason": "Fold assignment IDs differ from target IDs",
            "missing_ids": len(labels.keys() - assignments.keys()),
            "extra_ids": len(assignments.keys() - labels.keys()),
        }
    pairs_by_fold = defaultdict(list)
    for (row_id, label), score in zip(labels.items(), scores, strict=True):
        pairs_by_fold[assignments[row_id]].append((score, label))
    per_fold = []
    for fold, pairs in sorted(pairs_by_fold.items()):
        value = metric.compute(pairs)
        per_fold.append(
            {
                "fold": fold,
                "rows": len(pairs),
                "status": "unknown" if conditional or value is None else "pass",
                "value": None if conditional else value,
                "conditional_value": value if conditional else None,
                "reason": metric.undefined_reason if value is None else None,
            }
        )
    return {
        **result,
        "status": "unknown" if conditional or any(row["status"] == "unknown" for row in per_fold) else "pass",
        "results": page(per_fold, spec.limit, spec.offset),
    }


def score_oof(run, spec):
    run = run.resolve()
    metric = METRICS[spec.metric]
    journal = read_journal(run)
    matches = journal.matching(spec.experiment_id)
    claim = None
    if len(matches) == 1 and spec.metric == "roc_auc":
        line, row = matches[0]
        claim = {"value": claimed_auc(row), "origin": "claimed", "evidence": journal.evidence(line)}
    result = {
        "experiment_id": spec.experiment_id,
        "experiment_records": len(matches),
        "split": "oof",
        "metric": spec.metric,
        "prediction_type": spec.prediction_type,
        "status": "unknown",
        "value": None,
        "conditional_value": None,
        "alignment": "unknown",
        "row_coverage": "unknown",
        "fold_provenance": "unknown",
        "claimed_metric": claim,
        "artifact_binding": "unknown",
    }
    if spec.predictions is None:
        return {**result, "reason": "Supply --predictions after identifying the experiment's file"}
    try:
        prediction_path = workspace_file(run, spec.predictions)
        if prediction_path.suffix not in {".csv", ".npy"}:
            return {**result, "status": "not_applicable", "reason": "Supported prediction formats are CSV and NPY"}
        target_column = spec.target_column if spec.target_column is not None else task_target(run)
        if target_column is None:
            return {**result, "reason": "Target column is unknown. Supply --target-column"}
        target_path = workspace_file(run, DEV_TARGETS)
        labels = read_column(target_path, spec.id_column, target_column, metric.parse_target)
        result.update(
            targets=artifact(target_path, DEV_TARGETS),
            target_column=target_column,
            id_column=spec.id_column,
            predictions=artifact(prediction_path, spec.predictions),
            target_rows=len(labels),
        )
        probability = spec.prediction_type == "probability"
        conditional = prediction_path.suffix == ".npy"
        if conditional:
            scores = read_npy(prediction_path, len(labels), probability)
            result["prediction_rows"] = len(scores)
            if len(scores) != len(labels):
                return {**result, "status": "fail", "row_coverage": "fail", "reason": "Prediction row count differs"}
            if not spec.assume_row_order:
                return {**result, "reason": "NPY has no IDs. Use --assume-row-order for a diagnostic metric"}
        else:
            by_id = read_column(
                prediction_path,
                spec.id_column,
                spec.prediction_column or target_column,
                partial(prediction_value, probability=probability),
            )
            result["prediction_rows"] = len(by_id)
            if by_id.keys() != labels.keys():
                return {
                    **result,
                    "status": "fail",
                    "alignment": "fail",
                    "row_coverage": "fail",
                    "reason": "Prediction IDs differ from target IDs",
                    "missing_ids": len(labels.keys() - by_id.keys()),
                    "extra_ids": len(by_id.keys() - labels.keys()),
                }
            scores = [by_id[row_id] for row_id in labels]
            result.update(
                alignment="matched_by_id",
                row_coverage="pass",
                row_order_matches=all(left == right for left, right in zip(by_id, labels, strict=True)),
            )
        value = metric.compute(zip(scores, labels.values(), strict=True))
        if value is not None:
            if conditional:
                result["conditional_value"] = value
            else:
                result.update(status="pass", value=value)
            if claim is not None and claim["value"] is not None:
                result["diagnostic_delta_from_claim"] = value - claim["value"]
        if value is None:
            result["reason"] = metric.undefined_reason
        elif conditional:
            result["reason"] = "Calculated assuming that NPY rows follow the order of exported train.csv"
        if spec.folds is not None:
            try:
                result["folds"] = score_folds(run, spec, metric, labels, scores, conditional)
            except FileNotFoundError as exc:
                result["folds"] = {"status": "unknown", "reason": str(exc)}
            except (ValueError, csv.Error) as exc:
                result["folds"] = {"status": "fail", "reason": str(exc)}
        return result
    except FileNotFoundError as exc:
        return {**result, "reason": str(exc)}
    except (ValueError, csv.Error) as exc:
        return {**result, "status": "fail", "reason": str(exc)}
    except (ImportError, OSError) as exc:
        return {**result, "status": "error", "reason": str(exc)}
