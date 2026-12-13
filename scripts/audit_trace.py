"""Read-only views of the agent's JSONL trace."""

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime

PAGE_SIZE = 2000
EVENT_FIELDS = ("timestamp", "event", "agent", "step", "attempt", "exit_code")
MODEL_EVENTS = {"model_request", "model_response", "model_error", "model_retry"}
COMMAND_EVENTS = {"command_start", "command_result", "command_error"}
TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)


def decode_record(raw):
    try:
        row = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    return row if isinstance(row, dict) else None


def read_events(stream):
    for line_number, raw in enumerate(stream, start=1):
        if raw.strip():
            yield line_number, decode_record(raw)


def event_type(row):
    value = row.get("event")
    return value if isinstance(value, str) and value else "unknown"


def agent_name(row):
    name = row.get("agent")
    return name if isinstance(name, str) and name else None


def event_reference(row, source, line_number):
    return {
        "source": source,
        "line_number": line_number,
        **{key: value for key in EVENT_FIELDS if type(value := row.get(key)) in (str, int)},
    }


def show_event(events, source, number, field, offset):
    for line_number, row in events:
        if line_number > number:
            break
        if line_number != number:
            continue
        if row is None:
            raise ValueError(f"{source}:{number}: invalid JSON event")
        result = event_reference(row, source, number)
        if field:
            value = row.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{source}:{number}: {field} is not text")
            end = offset + PAGE_SIZE
            result.update(
                field=field,
                offset=offset,
                text=None if value is None else value[offset:end],
                next_offset=end if value is not None and end < len(value) else None,
            )
        return result
    raise ValueError(f"{source}:{number}: event not found")


def preview(text: str, limit: int = 500) -> str:
    if len(text) <= limit:
        return text
    marker = "\n...[truncated]...\n"
    budget = limit - len(marker)
    if budget <= 0:
        return text[:limit]
    head = budget // 3
    tail = budget - head
    return text[:head] + marker + text[-tail:]


def timeline(events, source, agent, kind, errors, limit, offset, *, step=None):
    page = []
    matched = invalid = 0
    for line, row in events:
        if row is None:
            invalid += 1
            continue
        name = event_type(row)
        if agent is not None and agent_name(row) != agent:
            continue
        if step is not None and row.get("step") != step:
            continue
        if kind is not None and name not in kind:
            continue
        if errors and not (name in {"model_error", "protocol_error"} or command_failed(name, row)):
            continue
        if offset <= matched < offset + limit:
            event = event_reference(row, source, line)
            for field in ("command", "stdout", "stderr", "error"):
                if isinstance(value := row.get(field), str) and value:
                    event[field] = preview(value, limit=700 if field == "command" else 500)
            page.append(event)
        matched += 1
    return {
        "events": page,
        "matched": matched,
        "invalid_lines": invalid,
        "next_offset": offset + limit if offset + limit < matched else None,
    }


def command_failed(kind, row):
    code = row.get("exit_code")
    return kind == "command_error" or (kind == "command_result" and type(code) is int and code != 0)


def positive_int(value):
    return value if type(value) is int and value > 0 else None


def as_dict(value):
    return value if isinstance(value, dict) else {}


def timestamp(row):
    value = row.get("timestamp")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is not None:
            return parsed
    return None


def elapsed(start, end):
    if start is not None and end is not None and end >= start:
        return (end - start).total_seconds()
    return None


def response_usage(response):
    usage = as_dict(response.get("usage"))
    fields = {
        "input_tokens": usage.get("prompt_tokens"),
        "cached_input_tokens": as_dict(usage.get("prompt_tokens_details")).get("cached_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": as_dict(usage.get("completion_tokens_details")).get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    tokens = {name: value if type(value) is int and value >= 0 else None for name, value in fields.items()}
    cached = tokens["cached_input_tokens"]
    inputs = tokens["input_tokens"]
    tokens["uncached_input_tokens"] = (
        inputs - cached if cached is not None and inputs is not None and cached <= inputs else None
    )
    cost = usage.get("cost")
    tokens["cost_usd"] = cost if type(cost) in (int, float) and 0 <= cost < float("inf") else None
    return tokens


def response_is_empty(response):
    choices = response.get("choices")
    if not isinstance(choices, list):
        return None
    if not choices:
        return True
    message = as_dict(choices[0]).get("message")
    if isinstance(message, dict) and "content" in message:
        content = message["content"]
        if content is None or isinstance(content, str):
            return not (content or "").strip()
    return None


class ResourceProfile:
    def __init__(self):
        self.counts = Counter()
        self.attempts = defaultdict(lambda: defaultdict(list))
        self.commands = defaultdict(lambda: defaultdict(list))
        self.timestamps = []
        self.first_line = None
        self.last_line = None

    def add(self, line, row):
        kind = event_type(row)
        stamp = timestamp(row)
        self.counts[kind] += 1
        if self.first_line is None:
            self.first_line = line
        self.last_line = line
        if stamp is not None:
            self.timestamps.append(stamp)
        step = positive_int(row.get("step"))
        agent = agent_name(row)
        if kind in MODEL_EVENTS:
            attempt = positive_int(row.get("attempt"))
            if kind == "model_request" and attempt is not None and attempt > 1:
                self.counts["retry_requests"] += 1
            if kind == "model_response":
                choices = as_dict(row.get("response")).get("choices")
                if isinstance(choices, list) and choices and as_dict(choices[0]).get("finish_reason") == "length":
                    self.counts["truncated_completions"] += 1
            if kind == "model_retry" or step is None or attempt is None:
                return
            response = as_dict(row.get("response"))
            detail = (response_usage(response), response_is_empty(response)) if kind == "model_response" else None
            self.attempts[(agent, step, attempt)][kind].append((stamp, detail))
        elif kind in COMMAND_EVENTS:
            if command_failed(kind, row):
                self.counts["command_execution_errors"] += 1
            if step is not None:
                self.commands[agent, step][kind].append(stamp)

    def result(self, source, invalid_lines):
        calls = self.counts["model_request"]
        usage_rows, latencies = [], []
        successful = empty = failed = 0
        for attempt in self.attempts.values():
            requests, responses, errors = (attempt[kind] for kind in ("model_request", "model_response", "model_error"))
            if len(requests) != 1 or len(responses) > 1 or len(errors) > 1:
                continue
            if responses:
                end, (usage, is_empty) = responses[0]
                usage_rows.append(usage)
                successful += is_empty is False
                empty += is_empty is True
            elif errors:
                end, _ = errors[0]
                failed += 1
            else:
                continue
            duration = elapsed(requests[0][0], end)
            if duration is not None:
                latencies.append(duration)

        tool_times = []
        for command in self.commands.values():
            ends = command["command_result"] + command["command_error"]
            if len(command["command_start"]) == 1 and len(ends) == 1:
                duration = elapsed(command["command_start"][0], ends[0])
                if duration is not None:
                    tool_times.append(duration)

        complete_usage = calls > 0 and not invalid_lines and len(usage_rows) == calls == self.counts["model_response"]
        totals = {}
        for field in (*TOKEN_FIELDS, "cost_usd"):
            values = [usage[field] for usage in usage_rows]
            totals[field] = None
            if complete_usage and None not in values:
                totals[field] = math.fsum(values) if field == "cost_usd" else sum(values)
        observed_input = [usage["input_tokens"] for usage in usage_rows if usage["input_tokens"] is not None]
        command_starts = self.counts["command_start"]
        bounds = [min(self.timestamps), max(self.timestamps)] if len(self.timestamps) >= 2 else []
        return {
            "llm_calls": calls,
            "successful_llm_calls": successful,
            "failed_llm_calls": failed,
            "model_error_events": self.counts["model_error"],
            "empty_responses": empty,
            "unknown_llm_outcomes": calls - successful - failed - empty,
            "retry_requests": self.counts["retry_requests"],
            "retry_events": self.counts["model_retry"],
            "truncated_completions": self.counts["truncated_completions"],
            **totals,
            "responses_with_matched_requests": len(usage_rows),
            "max_input_tokens_observed": max(observed_input, default=None),
            "llm_latency_seconds_sum": math.fsum(latencies)
            if calls and len(latencies) == calls and not invalid_lines
            else None,
            "bash_commands": command_starts,
            "command_execution_errors": self.counts["command_execution_errors"],
            "protocol_errors": self.counts["protocol_error"],
            "tool_execution_seconds_sum": (
                math.fsum(tool_times)
                if command_starts and len(tool_times) == command_starts and not invalid_lines
                else None
            ),
            "observed_wall_seconds": elapsed(*bounds) if bounds else None,
            "first_event": {"source": source, "line_number": self.first_line} if self.first_line is not None else None,
            "last_event": {"source": source, "line_number": self.last_line} if self.last_line is not None else None,
        }


def profile_resources(events, source, by, limit, offset):
    overall = ResourceProfile()
    groups = defaultdict(ResourceProfile)
    invalid_lines = 0
    for line, row in events:
        if row is None:
            invalid_lines += 1
            continue
        overall.add(line, row)
        if by is None or event_type(row) == "run_config":
            continue
        agent = agent_name(row)
        if by == "agent":
            key = (agent,)
        elif by == "iteration":
            inferred = re.fullmatch(r"(?:planner|executor)([1-9][0-9]*)", agent or "")
            iteration = positive_int(row.get("iteration"))
            key = (iteration if iteration is not None else int(inferred[1]) if inferred else None,)
        else:
            key = (agent, positive_int(row.get("step")))
        groups[key].add(line, row)

    dimensions = {"agent": ("agent",), "iteration": ("iteration",), "step": ("agent", "step")}
    page = list(groups.items())[offset : offset + limit]
    return {
        "source": source,
        "invalid_lines": invalid_lines,
        "total": overall.result(source, invalid_lines),
        "groups": [{**dict(zip(dimensions[by], key)), **group.result(source, invalid_lines)} for key, group in page],
        "groups_total": len(groups),
        "next_offset": offset + limit if offset + limit < len(groups) else None,
    }
