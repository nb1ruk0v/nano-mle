"""Print live audit progress from the evaluator's existing trace."""

import re
import subprocess
from time import perf_counter

from audit_trace import as_dict, decode_record, elapsed, positive_int, response_usage, timestamp

HEARTBEAT_SECONDS = 30
TOOL_COMMAND = re.compile(r"(?:^|[\n;&|])\s*audit\s+(overview|timeline|event|resources|experiments|score|report)\b")


class AuditProgress:
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.started = self.last_output = self.activity_started = perf_counter()
        self.activity = "Ожидание запуска Evaluation Agent"
        self.event_started = None

    def print_progress(self, message):
        now = perf_counter()
        minutes, seconds = divmod(int(now - self.started), 60)
        print(f"[Аудит +{minutes:02d}:{seconds:02d}] {message}", flush=True)
        self.last_output = now

    def start_activity(self, message, row):
        self.activity = message
        self.activity_started = perf_counter()
        self.event_started = timestamp(row)
        self.print_progress(message)

    def finish_activity(self, message, row):
        duration = elapsed(self.event_started, timestamp(row))
        self.activity = None
        self.event_started = None
        if duration is not None:
            message += f" · {duration:.1f} с"
        self.print_progress(message)

    def show_event(self, row):
        step = positive_int(row.get("step"))
        if step is None:
            return
        label = f"Шаг {step}"
        attempt = positive_int(row.get("attempt"))
        if attempt is not None:
            label += f", попытка {attempt}"
            if limit := positive_int(row.get("attempt_limit")):
                label += f"/{limit}"

        match row.get("event"):
            case "model_request":
                self.start_activity(f"{label} · ожидание ответа модели", row)
            case "model_response":
                response = as_dict(row.get("response"))
                usage = response_usage(response)
                details = [
                    f"{name} {usage[key]}"
                    for key, name in (
                        ("input_tokens", "вход"),
                        ("output_tokens", "выход"),
                        ("reasoning_tokens", "рассуждение"),
                    )
                    if usage[key] is not None
                ]
                choices = response.get("choices")
                if isinstance(choices, list) and choices and as_dict(choices[0]).get("finish_reason") == "length":
                    details.append("достигнут лимит ответа")
                message = " · ".join([f"{label} · модель ответила", *details])
                self.finish_activity(message, row)
            case "model_retry":
                delay = positive_int(row.get("delay_seconds"))
                retry = f"повтор через {delay} с" if delay is not None else "ожидание повтора"
                self.start_activity(f"{label} · пустой ответ, {retry}", row)
            case "protocol_error":
                count = positive_int(row.get("consecutive_errors"))
                suffix = f" · подряд {count}" if count is not None else ""
                self.finish_activity(f"{label} · ошибка формата ответа{suffix}", row)
            case "model_error":
                reason = "лимит пустых ответов исчерпан" if row.get("reason") == "empty_response_limit" else "ошибка запроса к модели"
                self.finish_activity(f"{label} · {reason}", row)
            case "command_start":
                action = row.get("action")
                tool = TOOL_COMMAND.search(action) if isinstance(action, str) else None
                command = f"audit {tool[1]}" if tool else "bash-команда"
                self.start_activity(f"{label} · выполняется {command}", row)
            case "command_result":
                code = row.get("exit_code")
                result = f"exit {code}" if type(code) is int else "код неизвестен"
                self.finish_activity(f"{label} · bash завершён, {result}", row)
            case "command_error":
                self.finish_activity(f"{label} · сбой bash-команды", row)

    def refresh(self):
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                while (line := stream.readline()).endswith(b"\n"):
                    self.offset = stream.tell()
                    if (row := decode_record(line)) is not None:
                        self.show_event(row)
        except FileNotFoundError:
            pass

        now = perf_counter()
        if self.activity is not None and now - self.last_output >= HEARTBEAT_SECONDS:
            self.print_progress(f"{self.activity} · прошло {int(now - self.activity_started)} с")


def run_with_audit_progress(command, *, cwd, env, log, trace_path, timeout):
    progress = AuditProgress(trace_path)
    deadline = perf_counter() + timeout
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
        try:
            while child.poll() is None:
                progress.refresh()
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    child.wait(timeout=min(1, remaining))
                except subprocess.TimeoutExpired:
                    continue
            progress.refresh()
            return child.returncode
        finally:
            if child.poll() is None:
                child.kill()
