"""Views of declared experiments that preserve journal lines and duplicate IDs."""

import json
from dataclasses import dataclass

from audit_trace import positive_int, read_events

JOURNALS = ("experiments.jsonl", "workspace/experiments.jsonl")
LIST_FIELDS = ("experiment_id", "iteration", "role", "status", "ml_model", "feature_set", "model_fits")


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
