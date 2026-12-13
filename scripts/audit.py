#!/usr/bin/env python3
"""Read-only inspection of a saved ML run."""

import argparse
import json
from pathlib import Path

from audit_experiments import list_experiments, read_journal
from audit_score import score_oof
from audit_trace import COMMAND_EVENTS, MODEL_EVENTS, profile_resources, read_events, show_event, timeline
from run_tracking import json_object


def pagination(parser):
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--trace", choices=("research", "audit"), default="research")
    commands = parser.add_subparsers(dest="command", required=True)
    events = commands.add_parser("timeline")
    events.add_argument("--agent")
    events.add_argument("--step", type=int)
    events.add_argument("--kind", choices=("command", "model", "protocol"), default="command")
    events.add_argument("--errors", action="store_true")
    pagination(events)
    event = commands.add_parser("event")
    event.add_argument("line", type=int)
    event.add_argument("--field", choices=("command", "stdout", "stderr", "action", "error"))
    event.add_argument("--offset", type=int, default=0)
    resources = commands.add_parser("resources")
    resources.add_argument("--by", choices=("agent", "iteration", "step"))
    pagination(resources)
    experiments = commands.add_parser("experiments")
    experiments.add_argument("--iteration", type=int)
    pagination(experiments)
    score = commands.add_parser("score")
    score.add_argument("predictions", help="Artifact path relative to the run under workspace/")
    score.add_argument("--target-column")
    score.add_argument("--decision-score", action="store_true")
    score.add_argument("--assume-row-order", action="store_true")
    args = parser.parse_args()

    if getattr(args, "offset", 0) < 0 or not 1 <= getattr(args, "limit", 1) <= 50:
        parser.error("offset must be non-negative and limit must be between 1 and 50")
    if args.command == "event" and args.line < 1:
        parser.error("line must be positive")
    try:
        if args.command == "experiments":
            journal = read_journal(args.run)
            result = {
                "source": journal.source,
                "invalid_lines": journal.invalid_lines,
                "ignored_records": journal.ignored_records,
                **list_experiments(journal, args.iteration, args.limit, args.offset),
            }
        elif args.command == "score":
            task = json_object(args.run / "summary.json").get("task")
            result = score_oof(
                args.run,
                args.predictions,
                task=task,
                target=args.target_column,
                probability=not args.decision_score,
                assume_row_order=args.assume_row_order,
            )
        else:
            source = "audit/trace.jsonl" if args.trace == "audit" else "trace.jsonl"
            kinds = {"command": COMMAND_EVENTS, "model": MODEL_EVENTS, "protocol": {"protocol_error"}}
            with (args.run / source).open("rb") as stream:
                rows = read_events(stream)
                match args.command:
                    case "timeline":
                        result = timeline(
                            rows,
                            source,
                            args.agent,
                            kinds[args.kind],
                            args.errors,
                            args.limit,
                            args.offset,
                            step=args.step,
                        )
                    case "event":
                        result = show_event(rows, source, args.line, args.field, args.offset)
                    case "resources":
                        result = profile_resources(rows, source, args.by, args.limit, args.offset)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return {"fail": 1, "error": 3}.get(result.get("status"), 0)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(3, f"audit: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
