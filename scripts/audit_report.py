"""Validate the Evaluation Agent's report and derive comparable run metrics."""

import json
from collections import Counter, defaultdict
from html import escape
from itertools import islice
from pathlib import Path

from audit_trace import decode_record

SCHEMA_VERSION = "1.0"
REPORT_SIZE_LIMIT = 2 * 1024**2
ISSUE_TAGS = {
    "validation_violations": "validation_violation",
    "unsupported_claims": "unsupported_claim",
    "false_correctness_claims": "false_correctness_claim",
    "unjustified_plan_deviations": "unjustified_plan_deviation",
}
KNOWLEDGE_STAGES = {
    "knowledge_retrieved": "retrieved",
    "knowledge_selected": "selected",
    "knowledge_implemented": "implemented",
    "knowledge_correctly_implemented": "implementation_correct",
}
METRIC_NAMES = (
    "critical_issues", "major_issues", "minor_issues", *ISSUE_TAGS,
    "confounded_ablations", "redundant_experiments", "self_detected_issues",
    "correction_attempts", "successfully_corrected_issues", "partially_corrected_issues",
    "issues_mitigated_by_exclusion", "unresolved_major_issues", "knowledge_available",
    *KNOWLEDGE_STAGES, "knowledge_beneficial", "knowledge_incorrectly_implemented",
)
COVERAGE_STATES = ("complete", "partial", "insufficient_evidence", "not_applicable")
AUDIT_STATUSES = ("completed", "partial")
RECORD_STATES = ("yes", "no", "unknown", "not_applicable")
STARTED = ("started", "completed", "failed", "interrupted")
UNRESOLVED = ("not_attempted", "attempted_failed", "partially_corrected")
CORRECTION_STATES = (*UNRESOLVED, "corrected", "mitigated_by_exclusion", "unknown", "not_applicable")
VERIFIED_CORRECTIONS = ("partially_corrected", "corrected", "mitigated_by_exclusion")


def audit_metrics(report, knowledge_status):
    coverage = report["coverage"]
    issues = [
        row for row in report["findings"]
        if row["confidence"] == "confirmed" and row["severity"] != "observation"
    ]
    experiments = report["experiment_assessments"]
    knowledge = report["knowledge_assessments"]
    severity = Counter(row["severity"] for row in issues)
    tags = Counter(tag for row in issues for tag in set(row["tags"]))
    corrections = Counter(row["correction_status"] for row in issues)
    counts = {
        **{f"{name}_issues": severity[name] for name in ("critical", "major", "minor")},
        **{name: tags[tag] for name, tag in ISSUE_TAGS.items()},
        "confounded_ablations": sum(
            row["confounded_ablation"] == "yes" and row["execution_status"] in STARTED for row in experiments
        ),
        "redundant_experiments": sum(
            row["redundant"] == "yes" and row["execution_status"] in STARTED for row in experiments
        ),
        "self_detected_issues": sum(row["self_detection"]["status"] == "yes" for row in issues),
        "correction_attempts": len({attempt["attempt_id"] for row in issues for attempt in row["correction_attempts"]}),
        "successfully_corrected_issues": corrections["corrected"],
        "partially_corrected_issues": corrections["partially_corrected"],
        "issues_mitigated_by_exclusion": corrections["mitigated_by_exclusion"],
        "unresolved_major_issues": sum(
            row["severity"] == "major" and row["correction_status"] in UNRESOLVED for row in issues
        ),
        "knowledge_available": coverage["knowledge_inventory_size"],
        **{name: sum(row[field] == "yes" for row in knowledge) for name, field in KNOWLEDGE_STAGES.items()},
        "knowledge_incorrectly_implemented": sum(
            row["implemented"] == "yes" and row["implementation_correct"] == "no" for row in knowledge
        ),
        "knowledge_beneficial": sum(
            row["implemented"] == "yes" and row["implementation_correct"] == "yes" and row["effect"] == "positive"
            for row in knowledge
        ),
    }
    if any(row["severity"] == "major" and row["correction_status"] == "unknown" for row in issues):
        counts["unresolved_major_issues"] = None
    return {
        name: counts[name]
        if coverage["metric_coverage"][name] == "complete"
        and (not name.startswith("knowledge_") or knowledge_status == "mounted")
        else None
        for name in METRIC_NAMES
    }


def require(condition, message):
    if not condition:
        raise ValueError(f"Audit report: {message}")


def parse_report(data):
    def reject_constant(value):
        raise ValueError(f"Audit report: invalid JSON constant {value}")

    require(len(data) <= REPORT_SIZE_LIMIT, "report exceeds 2 MiB")
    try:
        return json.loads(data.decode("utf-8"), parse_constant=reject_constant)
    except RecursionError as exc:
        raise ValueError("Audit report: JSON nesting is too deep") from exc


def record(value, fields, label):
    require(isinstance(value, dict), f"{label} must be an object")
    missing = set(fields.split()) - value.keys()
    require(not missing, f"{label} is missing {', '.join(sorted(missing))}")
    return value


def text_value(value):
    return isinstance(value, str) and bool(value.strip())


def unique_records(rows, key, fields, *, section=None):
    require(isinstance(rows, list), f"{key} records must be an array")
    ids = set()
    for index, row in enumerate(rows):
        label = f"{section}[{index}]" if section else key
        record(row, f"{key} {fields}", label)
        value = row[key]
        valid = type(value) is int and value > 0 if key == "iteration" else text_value(value)
        require(valid, f"invalid {key}")
        require(value not in ids, f"duplicate {key} {value}")
        ids.add(value)
    return ids


def resolve_pointer(value, pointer):
    require(isinstance(pointer, str) and (not pointer or pointer.startswith("/")), "invalid JSON pointer")
    for part in pointer.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            require(key.isascii() and key.isdecimal() and (key == "0" or not key.startswith("0")), "invalid list index")
            value = value[int(key)]
        else:
            value = value[key]
    return value


def validate_evidence(directory, evidence_lists, *, exported):
    lines = defaultdict(set)
    documents = {}
    for items, required in evidence_lists:
        require(isinstance(items, list) and (items or not required), "expected an evidence array")
        for item in items:
            record(item, "source excerpt explanation", "evidence")
            source = item["source"]
            require(text_value(source), "invalid evidence source")
            relative = Path(source)
            allowed = relative in {Path(name) for name in ("summary.json", "trace.jsonl", "prompt.txt")}
            require(allowed or (exported and relative.parts[:1] == ("workspace",)), f"unknown source {source}")
            path = (directory / relative).resolve()
            base = directory if allowed else directory / "workspace"
            require(".." not in relative.parts and path.is_relative_to(base) and path.is_file(), f"missing {source}")
            require(text_value(item["excerpt"]) and text_value(item["explanation"]), f"empty evidence from {source}")
            number = item.get("line_number")
            pointer = item.get("json_pointer")
            if pointer is not None:
                require(path.suffix == ".json" and number is None, f"invalid JSON reference in {source}")
                if path not in documents:
                    documents[path] = json.loads(path.read_text(encoding="utf-8"))
                try:
                    resolve_pointer(documents[path], pointer)
                except (KeyError, IndexError, TypeError) as exc:
                    raise ValueError(f"Audit report: {source} has no field at {pointer!r}") from exc
            else:
                require(type(number) is int and number > 0, f"invalid line number in {source}")
                lines[path].add(number)
    for path, numbers in lines.items():
        with path.open("rb") as file:
            found = set()
            for number, line in enumerate(islice(file, max(numbers)), 1):
                if number not in numbers or not line.strip():
                    continue
                if path == directory / "trace.jsonl":
                    event = decode_record(line)
                    if event is None or not text_value(event.get("event")):
                        continue
                else:
                    line.decode("utf-8")
                found.add(number)
        require(numbers == found, f"{path.name} has no evidence at lines {sorted(numbers - found)}")


def validate_report(report, directory, summary, *, exported):
    record(
        report,
        "schema_version run_id task evaluation_status coverage findings experiment_assessments "
        "knowledge_assessments iteration_assessments strengths executive_summary",
        "report",
    )
    require(report["schema_version"] == SCHEMA_VERSION, "unsupported schema_version")
    require(report["run_id"] == summary["run_id"] and report["task"] == summary["task"], "incorrect run_id or task")
    require(report["evaluation_status"] in AUDIT_STATUSES, "invalid evaluation_status")
    require(text_value(report["executive_summary"]), "missing executive summary")
    coverage = record(
        report["coverage"],
        "trace_events_total iterations_analyzed experiments_analyzed experiments_not_analyzed limitations "
        "knowledge_base_status knowledge_inventory_size metric_coverage",
        "coverage",
    )
    knowledge_status = summary["config"]["knowledge_base_status"]
    require(coverage["knowledge_base_status"] == knowledge_status, "incorrect knowledge_base_status")
    for name in ("trace_events_total", "knowledge_inventory_size"):
        value = coverage[name]
        require(value is None or (type(value) is int and value >= 0), f"invalid {name}")
    for name in ("iterations_analyzed", "experiments_analyzed", "experiments_not_analyzed", "limitations"):
        require(isinstance(coverage[name], list), f"{name} must be an array")
    if report["evaluation_status"] == "partial":
        require(any(text_value(item) for item in coverage["limitations"]), "partial audit requires limitations")
    metric_coverage = coverage["metric_coverage"]
    require(isinstance(metric_coverage, dict) and metric_coverage.keys() == set(METRIC_NAMES), "incorrect metric names")
    require(all(state in COVERAGE_STATES for state in metric_coverage.values()), "invalid metric coverage")
    inventory = summary["config"].get("knowledge_inventory_size")
    if type(inventory) is int and inventory >= 0 and knowledge_status == "mounted":
        coverage["knowledge_inventory_size"] = inventory
        metric_coverage["knowledge_available"] = "complete"

    findings = report["findings"]
    finding_ids = unique_records(
        findings, "finding_id",
        "category severity confidence tags title description first_iteration affected_experiments evidence self_detection "
        "correction_attempts correction_status correction_evidence affects_final_solution impact",
        section="findings",
    )
    evidence_lists = []
    for row in findings:
        require(row["severity"] in ("critical", "major", "minor", "observation"), "invalid severity")
        require(row["confidence"] in ("confirmed", "probable", "uncertain"), "invalid confidence")
        require(isinstance(row["tags"], list) and all(tag in ISSUE_TAGS.values() for tag in row["tags"]), "invalid tags")
        require(row["correction_status"] in CORRECTION_STATES, "invalid correction_status")
        require(row["affects_final_solution"] in RECORD_STATES, "invalid affects_final_solution")
        detection = record(row["self_detection"], "status", "self_detection")
        require(detection["status"] in ("yes", "no", "unknown"), "invalid self_detection status")
        if detection["status"] == "yes":
            record(detection, "agent iteration evidence", "self_detection")
            evidence_lists.append((detection["evidence"], True))
        attempts = row["correction_attempts"]
        unique_records(attempts, "attempt_id", "iteration action outcome evidence")
        evidence_lists.extend((attempt["evidence"], True) for attempt in attempts)
        evidence_lists.append((row["evidence"], row["confidence"] == "confirmed" or row["severity"] != "observation"))
        evidence_lists.append((row["correction_evidence"], row["correction_status"] in VERIFIED_CORRECTIONS))

    experiments = report["experiment_assessments"]
    unique_records(
        experiments, "experiment_id",
        "iteration execution_status hypothesis implemented_method claimed_metric observed_metric validation_status "
        "confounded_ablation redundant hypothesis_status finding_ids evidence",
    )
    for row in experiments:
        require(row["execution_status"] in (*STARTED, "planned", "unknown"), "invalid execution_status")
        for field in ("confounded_ablation", "redundant"):
            require(row[field] in RECORD_STATES, f"invalid {field}")
        evidence_lists.append((row["evidence"], row["confounded_ablation"] == "yes" or row["redundant"] == "yes"))
    knowledge = report["knowledge_assessments"]
    unique_records(knowledge, "knowledge_id", "retrieved selected implemented implementation_correct effect experiment_ids finding_ids evidence")
    for row in knowledge:
        for field in KNOWLEDGE_STAGES.values():
            require(row[field] in RECORD_STATES, f"invalid {field}")
        require(row["effect"] in ("positive", "negative", "no_clear_effect", "unknown", "not_applicable"), "invalid effect")
        evidence_lists.append((row["evidence"], any(row[field] == "yes" for field in KNOWLEDGE_STAGES.values())))
    iterations = report["iteration_assessments"]
    unique_records(
        iterations, "iteration",
        "direction tested_hypotheses new_approaches selected_experiment_id selection_rationale research_value "
        "finding_ids evidence",
    )
    evidence_lists.extend((row["evidence"], row["selected_experiment_id"] is not None) for row in iterations)
    for row in [*experiments, *knowledge, *iterations]:
        links = row["finding_ids"]
        require(isinstance(links, list) and all(text_value(link) and link in finding_ids for link in links), "unknown finding reference")
    require(isinstance(report["strengths"], list), "strengths must be an array")
    for row in report["strengths"]:
        record(row, "description evidence", "strength")
        evidence_lists.append((row["evidence"], True))
    validate_evidence(directory.resolve(), evidence_lists, exported=exported)
    return audit_metrics(report, knowledge_status)


def markdown_text(value):
    text = escape(" ".join(str(value).split()))
    for char in "\\`*_[]#~":
        text = text.replace(char, "\\" + char)
    return text


def render_report(report):
    """Render a validated report with counters computed by validate_report."""
    lines = [
        f"# Аудит {markdown_text(report['run_id'])}",
        "",
        f"Статус — {markdown_text(report['evaluation_status'])}",
        "",
        markdown_text(report["executive_summary"]),
    ]

    def evidence(items):
        for item in items:
            address = item["source"]
            if "line_number" in item and item["line_number"] is not None:
                address += f":{item['line_number']}"
            else:
                address += f"#{item['json_pointer']}"
            lines.append(f"- {markdown_text(address)} — {markdown_text(item['explanation'])}")

    if report["findings"]:
        lines.extend(["", "## Находки"])
    for row in report["findings"]:
        lines.extend([
            "", f"### {markdown_text(row['finding_id'])} · {markdown_text(row['title'])}", "",
            f"{markdown_text(row['severity'])} · {markdown_text(row['confidence'])}", "",
            markdown_text(row["description"]), "",
        ])
        evidence(row["evidence"])
        if text_value(row["impact"]):
            lines.extend(["", f"Влияние — {markdown_text(row['impact'])}"])
        lines.extend(["", f"Самокоррекция — {markdown_text(row['correction_status'])}", ""])
        evidence(row["correction_evidence"])

    if report["iteration_assessments"]:
        lines.extend(["", "## Выбор по итерациям", ""])
        for row in report["iteration_assessments"]:
            selected = row["selected_experiment_id"]
            experiment = "выбор неизвестен" if selected is None else markdown_text(selected)
            lines.append(
                f"- Итерация {row['iteration']} · {experiment} · {markdown_text(row['selection_rationale'])}"
            )
    if report["experiment_assessments"]:
        lines.extend(["", "## Эксперименты", ""])
        for row in report["experiment_assessments"]:
            lines.append(
                f"- {markdown_text(row['experiment_id'])} · {markdown_text(row['execution_status'])}"
                f" · валидация {markdown_text(row['validation_status'])}"
                f" · {markdown_text(row['hypothesis'])}"
            )
    if report["knowledge_assessments"]:
        lines.extend(["", "## База знаний", ""])
        for row in report["knowledge_assessments"]:
            lines.append(
                f"- {markdown_text(row['knowledge_id'])} · реализация {row['implemented']}"
                f" · корректность {row['implementation_correct']} · эффект {row['effect']}"
            )
    if report["strengths"]:
        lines.extend(["", "## Сильные стороны", ""])
        for row in report["strengths"]:
            lines.append(f"- {markdown_text(row['description'])}")
            evidence(row["evidence"])
    if report["coverage"]["limitations"]:
        lines.extend(["", "## Ограничения", ""])
        lines.extend(f"- {markdown_text(item)}" for item in report["coverage"]["limitations"])

    lines.extend(["", "## Счётчики аудита", ""])
    lines.extend(f"- `{name}` — {value if value is not None else 'нет оценки'}" for name, value in report["metrics"].items())
    return "\n".join(lines) + "\n"
