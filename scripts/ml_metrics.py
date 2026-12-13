"""Pure metric and input validation shared by dev and holdout scoring."""

import csv
import hashlib
import math
from itertools import groupby
from operator import itemgetter

BINARY_TARGETS = {"task-001": "is_fraud", "task-002": "satisfaction"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def binary_label(value):
    match value.strip().lower():
        case "1" | "1.0" | "true":
            return 1
        case "0" | "0.0" | "false":
            return 0
        case _:
            raise ValueError("Ожидалась бинарная метка (0/1 или False/True)")


def prediction_value(value, *, probability):
    try:
        score = float(value)
    except ValueError as exc:
        raise ValueError("Prediction is not numeric") from exc
    if not math.isfinite(score):
        raise ValueError("Prediction is not finite")
    if probability and not 0 <= score <= 1:
        raise ValueError("Probability is outside [0, 1]")
    return score


def read_column(path, id_column, value_column, parse_value, *, exact_schema=False):
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        needed = {id_column, value_column}
        if (
            len(needed) != 2
            or len(set(columns)) != len(columns)
            or not needed.issubset(columns)
            or (exact_schema and len(columns) != 2)
        ):
            raise ValueError(f"{path.name}: expected distinct columns {id_column} and {value_column}")
        id_index, value_index = columns.index(id_column), columns.index(value_column)
        for line, row in enumerate(reader, start=2):
            if len(row) != len(columns):
                raise ValueError(f"{path.name}: incorrect column count at record {line}")
            row_id = row[id_index]
            if not row_id.strip() or row_id in values:
                raise ValueError(f"{path.name}: empty or duplicate ID at record {line}")
            try:
                values[row_id] = parse_value(row[value_index])
            except ValueError as exc:
                raise ValueError(f"{path.name}: invalid value at record {line} ({exc})") from exc
    return values


def roc_auc(score_label_pairs):
    """Return rank AUC with half-credit for ties, or None for a single class."""
    negatives_below = positives = twice_wins = 0
    for _, group in groupby(sorted(score_label_pairs), key=itemgetter(0)):
        group_positives = group_size = 0
        for _, label in group:
            group_positives += label
            group_size += 1
        group_negatives = group_size - group_positives
        twice_wins += group_positives * (2 * negatives_below + group_negatives)
        positives += group_positives
        negatives_below += group_negatives
    return twice_wins / (2 * positives * negatives_below) if positives and negatives_below else None
