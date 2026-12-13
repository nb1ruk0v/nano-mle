import os
import argparse
import tomllib
from functools import partial
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from environment import run
from model import make_chat
from tracing import TraceWriter


def parse_args():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--prompt", help="текст задачи")
    task.add_argument("--prompt-file", type=Path, help="Файл с текством задачи")
    parser.add_argument("--trace-file", type=Path, help="Append requests, responses and command results as JSONL")
    parser.add_argument("--cycles", type=int, default=None, help="Сколько циклов выполнить (по умолчанию все из конфига)")
    parser.add_argument("--evaluate", action="store_true", help="Run only the Evaluation Agent")
    return parser.parse_args()


def build_agent(cfg: dict, trace_name: str, client: OpenAI, trace: TraceWriter | None) -> Agent:
    t = partial(trace, agent=trace_name) if trace else None
    chat = make_chat(
        client=client,
        model_name=cfg["model"],
        max_tokens=cfg["max_tokens"],
        reasoning_effort=cfg["reasoning_effort"],
        trace=t,
        provider=cfg.get("provider"),
        max_empty_response_retry_delay_seconds=cfg.get("max_empty_response_retry_delay_seconds"),
    )
    return Agent(chat=chat, role_prompt=cfg["role_prompt"], max_steps=cfg["max_steps"], trace=t)


def run_stage(name: str, cfg: dict, prompt: str, client: OpenAI, trace: TraceWriter | None) -> None:
    agent = build_agent(cfg, name, client, trace)
    if not agent.run(command=prompt):
        raise SystemExit(f"{name} исчерпал лимит шагов")
    gate = cfg.get("gate_file")
    if gate and run(f"test -f {gate} && test -s {gate}").returncode:
        raise SystemExit(f"{name} завершился без непустого файла {gate}")


def resolve_cycles(config: dict, limit: int | None) -> list[dict]:
    explicit = config["cycles"]
    refinement = config.get("refinement")
    count = config.get("iterations", len(explicit))
    if type(count) is not int or count < 1:
        raise SystemExit("iterations должен быть положительным целым")
    if count > len(explicit) and refinement is None:
        raise SystemExit("Для дополнительных итераций нужна секция [refinement]")
    if limit is not None:
        if not 1 <= limit <= count:
            raise SystemExit(f"--cycles должен быть от 1 до {count}")
        count = limit
    return [
        explicit[index] if index < len(explicit) else refinement
        for index in range(count)
    ]


def main() -> None:
    args = parse_args()
    load_dotenv()
    config_path = Path(__file__).resolve().parent.parent / "agents.toml"
    with config_path.open("rb") as file:
        config = tomllib.load(file)

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        raise SystemExit("Текст задачи не должен быть пустым")

    trace = TraceWriter(args.trace_file) if args.trace_file else None
    if args.evaluate:
        if args.cycles is not None:
            raise SystemExit("--cycles несовместим с --evaluate")
        evaluation = config["evaluation"]
        role_prompt = (config_path.parent / evaluation["role_prompt_file"]).read_text(encoding="utf-8")
        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))
        run_stage("evaluation", {**evaluation, "role_prompt": role_prompt}, prompt, client, trace)
        return

    cycles = resolve_cycles(config, args.cycles)
    if trace:
        stages = [
            {name: {key: cycle[name][key] for key in ("model", "max_steps")} for name in ("planner", "executor")}
            for cycle in cycles
        ]
        models = sorted({stage[role]["model"] for stage in stages for role in stage})
        config_summary = {
            "architecture": "planner_executor",
            "iterations": len(stages),
            "model": models[0] if len(models) == 1 else models,
        }
        for role in ("planner", "executor"):
            budgets = [stage[role]["max_steps"] for stage in stages]
            config_summary[f"{role}_steps"] = budgets[0] if len(set(budgets)) == 1 else budgets
        if len(models) > 1:
            config_summary["stages"] = stages
        trace("run_config", config=config_summary)
    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))

    total = len(cycles)
    for i, cycle in enumerate(cycles, start=1):
        status = "Последняя итерация." if i == total else "Промежуточная итерация."
        context = f"\n\n# Контекст запуска\nИтерация {i} из {total}. {status}"

        planner = cycle["planner"]
        if gate := planner.get("gate_file"):
            plan = gate.replace("{iteration}", str(i))
            planner = {**planner, "gate_file": plan}
            context += f"\nПуть к исследовательскому плану текущей итерации — {plan}."

        for role, cfg in (("planner", planner), ("executor", cycle["executor"])):
            stage = {**cfg, "role_prompt": cfg["role_prompt"] + context}
            run_stage(f"{role}{i}", stage, prompt, client, trace)


if __name__ == "__main__":
    main()
