"""Recalculate dev ROC-AUC from exported predictions and labels."""

import csv
from functools import partial
from pathlib import Path

from ml_metrics import BINARY_TARGETS, binary_label, prediction_value, read_column, roc_auc, sha256

DEV_TARGETS = Path("workspace/train.csv")


def workspace_file(run, relative):
    root = run / "workspace"
    if relative.is_absolute() or relative.parts[:1] != ("workspace",) or ".." in relative.parts:
        raise ValueError(f"{relative}: expected a path under workspace/")
    path = (run / relative).resolve()
    if root.is_symlink() or not path.is_relative_to(root):
        raise ValueError(f"{relative}: path escapes the exported workspace")
    if not path.is_file():
        raise FileNotFoundError(f"{relative}: file unavailable")
    return path


def score_oof(run, predictions, *, task=None, target=None, probability=True, assume_row_order=False):
    run = run.resolve()
    result = {"status": "unknown", "alignment": "unknown", "value": None, "conditional_value": None}
    target = target or (BINARY_TARGETS.get(task) if isinstance(task, str) else None)
    if not target:
        return {**result, "reason": "Target column is unknown"}
    try:
        path = workspace_file(run, Path(predictions))
        if path.suffix not in {".csv", ".npy"}:
            raise ValueError("Supported prediction formats are CSV and NPY")
        train = workspace_file(run, DEV_TARGETS)
        labels = read_column(train, "id", target, binary_label)
        result.update(
            predictions={"source": str(predictions), "sha256": sha256(path)},
            targets={"source": str(DEV_TARGETS), "sha256": sha256(train)},
            target_rows=len(labels),
        )
        if path.suffix == ".csv":
            scores = read_column(path, "id", target, partial(prediction_value, probability=probability))
            result["prediction_rows"] = len(scores)
            if scores.keys() != labels.keys():
                result.update(
                    alignment="fail",
                    missing_ids=len(labels.keys() - scores.keys()),
                    extra_ids=len(scores.keys() - labels.keys()),
                )
                raise ValueError("Prediction IDs differ from target IDs")
            result.update(alignment="matched_by_id", row_order_matches=all(a == b for a, b in zip(scores, labels)))
            value = roc_auc((scores[row_id], label) for row_id, label in labels.items())
            if value is not None:
                return {**result, "status": "pass", "value": value}
        else:
            import numpy as np

            with path.open("rb") as stream:
                if stream.read(6) != b"\x93NUMPY":
                    raise ValueError("Expected a numeric .npy file")
            scores = np.load(path, mmap_mode="r", allow_pickle=False)
            if scores.ndim != 1 or scores.dtype.kind not in "fiu":
                raise ValueError("Expected a one-dimensional array of real prediction scores")
            result["prediction_rows"] = len(scores)
            if len(scores) != len(labels):
                raise ValueError("Prediction row count differs")
            if not np.isfinite(scores).all():
                raise ValueError("Predictions contain NaN or Inf")
            if probability and ((scores < 0).any() or (scores > 1).any()):
                raise ValueError("Probability is outside [0, 1]")
            if not assume_row_order:
                return {**result, "reason": "NPY has no IDs. Use --assume-row-order for a diagnostic metric"}
            value = roc_auc(zip(scores, labels.values(), strict=True))
            if value is not None:
                return {**result, "conditional_value": value, "reason": "Assuming the order of exported train.csv"}
        return {**result, "reason": "ROC-AUC requires both classes"}
    except FileNotFoundError as exc:
        return {**result, "reason": str(exc)}
    except (ValueError, csv.Error) as exc:
        return {**result, "status": "fail", "reason": str(exc)}
    except (ImportError, OSError) as exc:
        return {**result, "status": "error", "reason": str(exc)}
