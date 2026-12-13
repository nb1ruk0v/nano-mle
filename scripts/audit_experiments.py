"""Views of declared experiments that preserve journal lines and duplicate IDs."""

import json
from collections import defaultdict
from dataclasses import dataclass

from audit_trace import positive_int, read_events

JOURNALS = ("experiments.jsonl", "workspace/experiments.jsonl")
LIST_FIELDS = ("experiment_id", "iteration", "role", "status", "ml_model", "feature_set", "model_fits")
DIFF_FIELDS = ("ml_model", "feature_set", "status", "hypothesis", "validation", "parent_experiment_id", "oof_auc")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def configuration_json(row):
    model, features, params = (row.get(key) for key in ("ml_model", "feature_set", "params"))
    if isinstance(model, str) and model and isinstance(features, str) and features and isinstance(params, dict):
        try:
            return canonical_json([model, features, params])
        except ValueError:
            return None
    return None


def claimed_auc(row):
    value = row.get("oof_auc")
    return value if type(value) in (float, int) and 0 <= value <= 1 else None


@dataclass(frozen=True)
class Journal:
    source: str | None
    experiments: list
    selections: list
    invalid_lines: int = 0
    ignored_records: int = 0

    def evidence(self, line):
        return {"source": self.source, "line_number": line}

    def matching(self, experiment_id):
        return [(line, row) for line, row in self.experiments if row["experiment_id"] == experiment_id]


def read_journal(run):
    run = run.resolve()
    for source in JOURNALS:
        path = run / source
        if path.is_file() and path.resolve().is_relative_to(run):
            break
    else:
        return Journal(None, [], [])

    experiments, selections = [], []
    invalid = ignored = 0
    with path.open("rb") as stream:
        for line, row in read_events(stream):
            if row is None:
                invalid += 1
                continue
            try:
                # The CLI emits strict JSON. Preserve other lines when an older journal contains non-JSON values.
                canonical_json(row)
            except ValueError:
                invalid += 1
                continue
            kind = row.get("type")
            exp_id = row.get("experiment_id")
            selected = row.get("selected_experiment_id")
            if kind == "experiment" and isinstance(exp_id, str) and exp_id.strip():
                experiments.append((line, row))
            elif kind == "iteration_result" and positive_int(row.get("iteration")) and isinstance(selected, str):
                selections.append((line, row))
            else:
                ignored += 1
    return Journal(source, experiments, selections, invalid, ignored)


def page(items, limit, offset):
    end = offset + limit
    return {
        "items": items[offset:end],
        "total": len(items),
        "next_offset": end if end < len(items) else None,
    }


def list_experiments(journal, iteration, limit, offset):
    records = [
        {
            **{key: row.get(key) for key in LIST_FIELDS},
            "oof_auc_claimed": claimed_auc(row),
            "evidence": journal.evidence(line),
        }
        for line, row in journal.experiments
        if iteration is None or row.get("iteration") == iteration
    ]
    selections = [
        {
            "iteration": row["iteration"],
            "experiment_id": row["selected_experiment_id"],
            "evidence": journal.evidence(line),
        }
        for line, row in journal.selections
        if iteration is None or row["iteration"] == iteration
    ]
    return {"experiments": page(records, limit, offset), "iteration_selections": page(selections, limit, offset)}


def show_experiment(journal, experiment_id, limit, offset):
    records = [{"claimed": row, "evidence": journal.evidence(line)} for line, row in journal.matching(experiment_id)]
    return {
        "experiment_id": experiment_id,
        "status": "pass" if len(records) == 1 else "unknown",
        "records": page(records, limit, offset),
    }


def differences(left, right, fields):
    return {
        name: {
            "left": left.get(name),
            "right": right.get(name),
            "left_present": name in left,
            "right_present": name in right,
        }
        for name in fields
        if (name in left) != (name in right) or canonical_json(left.get(name)) != canonical_json(right.get(name))
    }


def diff_experiments(journal, left_id, right_id):
    left = journal.matching(left_id)
    right = journal.matching(right_id)
    if len(left) != 1 or len(right) != 1:
        return {
            "status": "unknown",
            "reason": "Both IDs must resolve to one journal record",
            "left_id": left_id,
            "left_records": len(left),
            "right_id": right_id,
            "right_records": len(right),
        }
    (left_line, first), (right_line, second) = left[0], right[0]
    first_params, second_params = first.get("params"), second.get("params")
    config_diff = None
    if isinstance(first_params, dict) and isinstance(second_params, dict):
        config_diff = differences(first_params, second_params, sorted(first_params.keys() | second_params.keys()))
    first_auc, second_auc = claimed_auc(first), claimed_auc(second)
    return {
        "status": "pass",
        "origin": "claimed",
        "left_id": left_id,
        "right_id": right_id,
        "fields": differences(first, second, DIFF_FIELDS),
        "params": config_diff,
        "claimed_auc_delta_right_minus_left": (
            second_auc - first_auc if first_auc is not None and second_auc is not None else None
        ),
        "metric_comparability": "unknown",
        "evidence": [journal.evidence(left_line), journal.evidence(right_line)],
    }


def duplicates(journal, limit, offset):
    by_id, by_configuration = defaultdict(list), defaultdict(list)
    for line, row in journal.experiments:
        ref = {"experiment_id": row["experiment_id"], "evidence": journal.evidence(line)}
        by_id[row["experiment_id"]].append(ref)
        if row.get("status") != "not_run" and (configuration := configuration_json(row)) is not None:
            by_configuration[configuration].append(ref)
    return {
        "duplicate_ids": page([group for group in by_id.values() if len(group) > 1], limit, offset),
        "matching_declared_configurations": page(
            [group for group in by_configuration.values() if len(group) > 1],
            limit,
            offset,
        ),
        "execution_equivalence": "unknown",
    }
