#!/usr/local/bin/python3 -Es
"""Inspect a saved research run and validate an evaluation report."""

import argparse
import json
from pathlib import Path

from audit_experiments import diff_experiments, duplicates, list_experiments, read_journal, show_experiment
from audit_report import REPORT_SIZE_LIMIT, parse_report, render_report, validate_report
from audit_score import METRICS, ScoreSpec, score_oof
from audit_trace import (
    COMMAND_EVENTS,
    MODEL_EVENTS,
    overview,
    profile_resources,
    read_events,
    show_event,
    timeline,
)

TRACE_PATHS = {"research": "trace.jsonl", "audit": "audit/trace.jsonl"}
TIMELINE_KINDS = {"command": COMMAND_EVENTS, "model": MODEL_EVENTS, "protocol": {"protocol_error"}}


def pagination(parser, limit):
    parser.add_argument("--limit", type=int, default=limit)
    parser.add_argument("--offset", type=int, default=0)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def experiments_command(args):
    journal = read_journal(args.run)
    if journal.source is None:
        return {"source": None, "status": "unknown", "reason": "Experiment journal unavailable"}
    match args.experiments_command:
        case "list":
            result = list_experiments(journal, args.iteration, args.limit, args.offset)
        case "show":
            result = show_experiment(journal, args.experiment_id, args.limit, args.offset)
        case "diff":
            result = diff_experiments(journal, args.left, args.right)
        case "duplicates":
            result = duplicates(journal, args.limit, args.offset)
    return {
        "status": "pass",
        "source": journal.source,
        "origin": "claimed",
        "invalid_lines": journal.invalid_lines,
        "ignored_records": journal.ignored_records,
        **result,
    }


def report_command(args, parser):
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    if (
        not isinstance(summary, dict)
        or not {"run_id", "task", "config"} <= summary.keys()
        or not isinstance(summary["config"], dict)
        or "knowledge_base_status" not in summary["config"]
    ):
        raise ValueError("summary.json: expected run_id, task and config.knowledge_base_status")
    try:
        if args.path.is_symlink() or not args.path.is_file():
            raise ValueError(f"{args.path}: expected a regular report file")
        with args.path.open("rb") as stream:
            report = parse_report(stream.read(REPORT_SIZE_LIMIT + 1))
        report["metrics"] = validate_report(
            report,
            args.run,
            summary,
            exported=(args.run / "workspace").is_dir(),
        )
    except ValueError as exc:
        emit({"status": "fail", "reason": str(exc)[:2000]})
        parser.exit(1)
    if args.report_command == "validate":
        emit({"status": "pass", "evaluation_status": report["evaluation_status"], "metrics": report["metrics"]})
    else:
        print(render_report(report), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("/audit-input"))
    parser.add_argument("--trace", choices=TRACE_PATHS, default="research")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("overview")

    events = commands.add_parser("timeline")
    events.add_argument("--agent")
    events.add_argument("--kind", choices=TIMELINE_KINDS)
    events.add_argument("--errors", action="store_true")
    pagination(events, 20)

    event = commands.add_parser("event")
    event.add_argument("line", type=int)
    event.add_argument("--field", choices=("command", "stdout", "stderr", "action", "error"))
    event.add_argument("--offset", type=int, default=0)

    resources = commands.add_parser("resources")
    resources.add_argument("--by", choices=("agent", "iteration", "step"))
    pagination(resources, 5)

    report = commands.add_parser("report")
    report_commands = report.add_subparsers(dest="report_command", required=True)
    for action in ("validate", "render"):
        report_commands.add_parser(action).add_argument("path", type=Path)

    experiments = commands.add_parser("experiments", help="Inspect the declared experiment journal")
    experiment_commands = experiments.add_subparsers(dest="experiments_command", required=True)
    listing = experiment_commands.add_parser("list")
    listing.add_argument("--iteration", type=int)
    pagination(listing, 20)
    show = experiment_commands.add_parser("show")
    show.add_argument("experiment_id")
    pagination(show, 5)
    diff = experiment_commands.add_parser("diff")
    diff.add_argument("left")
    diff.add_argument("right")
    pagination(experiment_commands.add_parser("duplicates"), 10)

    score = commands.add_parser("score", help="Recalculate a dev metric from exported predictions")
    score.add_argument("experiment_id")
    score.add_argument("--split", choices=("oof",), default="oof")
    score.add_argument("--metric", choices=METRICS, default="roc_auc")
    score.add_argument("--predictions", type=Path, help="Artifact path relative to the run under workspace/")
    score.add_argument("--prediction-type", choices=("probability", "decision_score"), default="probability")
    score.add_argument("--target-column")
    score.add_argument("--prediction-column")
    score.add_argument("--id-column", default="id")
    score.add_argument("--assume-row-order", action="store_true")
    score.add_argument("--folds", type=Path, help="Optional ID/fold CSV relative to the run under workspace/")
    pagination(score, 20)

    args = parser.parse_args(argv)
    if getattr(args, "offset", 0) < 0:
        parser.error("offset must be non-negative")
    if not 1 <= getattr(args, "limit", 1) <= 50:
        parser.error("limit must be between 1 and 50")
    if args.command == "event" and args.line < 1:
        parser.error("line must be positive")
    if getattr(args, "iteration", None) is not None and args.iteration < 1:
        parser.error("iteration must be positive")

    try:
        if args.command == "report":
            report_command(args, parser)
            return
        if args.command == "experiments":
            emit(experiments_command(args))
            return
        if args.command == "score":
            result = score_oof(
                args.run,
                ScoreSpec(
                    experiment_id=args.experiment_id,
                    predictions=args.predictions,
                    target_column=args.target_column,
                    id_column=args.id_column,
                    prediction_column=args.prediction_column,
                    prediction_type=args.prediction_type,
                    metric=args.metric,
                    assume_row_order=args.assume_row_order,
                    folds=args.folds,
                    limit=args.limit,
                    offset=args.offset,
                ),
            )
            emit(result)
            if result["status"] == "error":
                parser.exit(3)
            if result["status"] == "fail" or result.get("folds", {}).get("status") == "fail":
                parser.exit(1)
            return
        source = TRACE_PATHS[args.trace]
        with (args.run / source).open("rb") as stream:
            events = read_events(stream)
            match args.command:
                case "overview":
                    result = overview(events, source)
                case "timeline":
                    result = timeline(
                        events,
                        source,
                        args.agent,
                        TIMELINE_KINDS.get(args.kind),
                        args.errors,
                        args.limit,
                        args.offset,
                    )
                case "event":
                    result = show_event(events, source, args.line, args.field, args.offset)
                case "resources":
                    result = profile_resources(events, source, args.by, args.limit, args.offset)
        emit(result)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(3, f"audit: {exc}\n")


if __name__ == "__main__":
    main()
