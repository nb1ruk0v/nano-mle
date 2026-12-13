# nano-mle

A minimal machine learning engineering agent. The planner designs experiments,
and the executor runs shell commands in a Docker sandbox to train models and
produce predictions. The host can score those predictions on a held-out split
and run an independent Evaluation Agent before recording the results in Trackio.

The project supports OpenAI-compatible endpoints such as [Ollama](https://ollama.com/).

## How it works

```
task ──► LLM ──► ```bash …``` ──► shell ──► exit code + stdout + stderr ──┐
          ▲                                                               │
          └───────────────────── observation fed back ───────────────────┘
                         (repeat until the model replies "DONE")
```

- The system prompt (`src/agent.py`) constrains the model to reply with **exactly
  one** ` ```bash … ``` ` block per step, or the single word `DONE` when finished.
- A reply with invalid formatting consumes a step and prompts the model to try
  again. Three consecutive format errors stop the agent.
- Each command runs through `docker exec` in an isolated container and the
  `exit code / stdout / stderr` are appended to the conversation as the next
  observation.
- Each role has its own `max_steps` in `agents.toml`. On each iteration, the executor starts after the planner replies `DONE` and creates a nonempty plan at the configured path.

## Project layout

| Path | Purpose |
|------|---------|
| `src/agent.py` | The agent loop, response validation, and system prompt |
| `src/environment.py` | Executes Bash commands in the container |
| `src/model.py` | `make_chat` — an OpenAI-compatible chat closure |
| `src/main.py` | Entry point: builds the client from env and runs a task |
| `agents.toml` | Models, step budgets and role prompts for research and evaluation |
| `prompts/evaluation.md` | Evaluation Agent instructions and reporting contract |
| `scripts/run_task.py` | Launch an ML task in Docker and export its results |
| `scripts/holdout.py` | Prepare holdout splits and score predictions |
| `scripts/run_tracking.py` | Summarize and log experiments in Trackio |

## Requirements

- Python ≥ 3.14
- [uv](https://docs.astral.sh/uv/) for dependency management
- An OpenAI-compatible endpoint (Ollama by default)

## Setup

```bash
uv sync
cp .env.example .env
```

Set the endpoint and credentials in `.env`.

| Variable | Meaning |
|----------|---------|
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint, e.g. `http://localhost:11434/v1` for local Ollama |
| `OPENAI_API_KEY` | API key; any placeholder for Ollama, a real key for api.openai.com |

Set `iterations` in `agents.toml` to choose how many planner–executor cycles to run
(default in this repository is 3). The first cycle uses `[cycles.planner]` and
`[cycles.executor]`. Later cycles reuse `[refinement.planner]` and
`[refinement.executor]`. Each role has its own `model`, `max_steps` and
`role_prompt`. The host reads the config at the start of each run.

## Usage

With Docker running, build the image from the repository root.

```bash
docker build -t nano-mle-sandbox:local .
```

The host launcher uses the current host copy of `agents.toml`, so changing
the number of iterations takes effect on the next run with the existing image.

Prepare a dedicated directory containing only the files the agent may read and
modify. The launcher copies it into `/workspace`.
The repository's `knowledge` directory is mounted read-only at `/knowledge`;
use `--knowledge-dir /path/to/directory` to select another existing directory.
Knowledge files are not included in the exported workspace. No image rebuild is needed
when updating them on the host.
For example, using the existing local task inputs:

```bash
.venv/bin/python scripts/run_task.py \
  --input-dir runs/task-001/workspace \
  --prompt-file runs/task-001/workspace/task.txt
```

### Local holdout for ML tasks

Prepare the fixed 15% stratified splits from the original `workspace/train.csv`
files once. This command preserves the source data and refuses to replace an
existing split.

```bash
.venv/bin/python scripts/holdout.py task-001 task-002
```

For each task, `runs/<task>/holdout-v1/input/` contains the reduced training
set, unlabeled holdout features, a submission template and the task prompt.
The host keeps the labels in the sibling `private/` directory.
The launcher verifies the prepared files against `manifest.json` before
copying only `input/` to the container. Holdout runs mount a knowledge
directory only when explicitly selected with `--knowledge-dir`. Use a
dedicated knowledge directory containing no original datasets or holdout labels.

Run both tasks with a fresh agent and container for each:

```bash
bash scripts/run_tasks.sh
```

To run one split, use `bash scripts/run_tasks.sh task-001` or pass its
`--holdout-dir` to `scripts/run_task.py`. The agent selects its final model
using training validation and saves predictions as `/workspace/submission_iterN.csv`
for each iteration and `/workspace/submission.csv` for the final model. After
export, the host matches predictions to private labels by `id` and records
ROC-AUC and any missing or invalid iteration files in `runs/<run_id>/evaluation.json`.
Available iteration files are scored after a failed agent run if export succeeds.
Final scoring requires a successful agent run and export. The sequence stops
if a launcher exits with an error.

### Evaluation Agent

The launcher creates `summary.json` after research, export and any holdout scoring,
then runs the Evaluation Agent once in a separate sandbox. The auditor can read
the summary, research trace, task prompt and any exported workspace. The holdout
labels stay on the host. A failed research run with a trace can receive an audit
with partial coverage.

The auditor's model and step budget are in `[evaluation]` in `agents.toml`.
The optional `provider` setting passes routing options to OpenRouter for the
auditor. Remove the setting to restore automatic provider selection.
The auditor allows up to ten attempts at a step that returns empty answers.
`max_empty_response_retry_delay_seconds` caps the wait between attempts at 8 seconds by default.
Use `--audit-timeout` to change its wall-clock budget from the default 3600 seconds.
The auditor writes `evaluation.json` and runs `audit report validate` before finishing.
The host uses the same validator, derives the counters in
`runs/<run_id>/audit/evaluation.json`, and renders the Russian Markdown report in
`audit/evaluation.md`. The auditor's command log and trace are in `audit/`.
The terminal shows live progress for model calls, retries, shell commands and
host validation. A status line appears every 30 seconds during long waits.
The detailed command output stays in `audit/agent.log`.
Its status is recorded separately in `run.json`. A failed audit still allows
publication of the research results.

Run just the Evaluation Agent on saved research inputs:

```bash
.venv/bin/python scripts/run_task.py --audit-only 'runs/<run_id>' --cpus 6 --memory 10g
```

The launcher prints a new directory under `runs/audit-replays/`. It mounts the
saved summary, trace, prompt and exported workspace read-only. The new
`audit/` subdirectory contains the replay trace and report, and `replay.json`
records its status and input hashes. To profile its resources, pass the
printed directory to `scripts/audit.py --run ... --trace audit resources`.

The audit sandbox includes the read-only `audit` CLI. The same commands work locally
on a saved run:

```bash
run='runs/<run_id>'
.venv/bin/python scripts/audit.py --run "$run" overview
.venv/bin/python scripts/audit.py --run "$run" timeline --kind command --errors
.venv/bin/python scripts/audit.py --run "$run" event 114 --field stdout
.venv/bin/python scripts/audit.py --run "$run" resources --by agent
.venv/bin/python scripts/audit.py --run "$run" --trace audit resources --by step
.venv/bin/python scripts/audit.py --run "$run" experiments list
.venv/bin/python scripts/audit.py --run "$run" experiments diff E0 E1
.venv/bin/python scripts/audit.py --run "$run" score E0 --predictions workspace/oof_E0.npy --assume-row-order
.venv/bin/python scripts/audit.py --run "$run" report validate "$run/audit/evaluation.json"
```

Event references use physical trace line numbers. `timeline`, `resources`, and event
fields expose an offset for the next page when more data is available. Resource totals
come from matched requests and responses. Missing measurements are `null`.
`failed_llm_calls` counts recorded request errors without a response, while
`empty_responses` counts empty completions. Durations are derived from trace timestamps.

`experiments` shows declared values alongside their original journal lines. Use
`experiments show ID` to see all records with that ID and `experiments duplicates`
to find duplicate IDs and matching declared configurations.

`score` recalculates binary ROC-AUC against the exported `workspace/train.csv`.
Supply the prediction file explicitly. For CSV, the scorer joins on `id` and
requires exact ID coverage. Set `--target-column` for additional tasks and
`--prediction-column` when the prediction header differs from the target.
Use `--prediction-type decision_score` for finite scores outside the probability range.
If an ID/fold CSV is available, pass it with `--folds workspace/folds.csv`.
NPY requires NumPy and has no row IDs. The explicit positional option returns
`conditional_value` while alignment stays `unknown`. Calculated values describe
the supplied file and exported labels. Provenance of the experiment and OOF
protocol still depends on evidence from the trace, code, or artifact registration.

### Trackio

The launcher writes `runs/<run_id>/summary.json` and logs the same run in the
local Trackio project `nano-swe` after evaluation. Use
`--description` for the purpose of the run and `--run-name` for an optional
label. The holdout directory supplies the task label by default. You can
override it with `--task` or record a knowledge revision with `--knowledge-version`.

```bash
.venv/bin/python scripts/run_task.py \
  --holdout-dir runs/task-001/holdout-v1 \
  --run-name fraud_001 \
  --description "Fixed folds and no knowledge base"
TRACKIO_DIR="$PWD/runs/.trackio" .venv/bin/trackio show --project nano-swe
```

In the dashboard, group by task and compare OOF, holdout and resource metrics
across runs. Each run has an experiments table when its executors supply
`workspace/experiments.jsonl`. Compare `results/iteration_N_auc` for the chosen
experiment's OOF score with `results/iteration_N_holdout_auc` from the host's
`evaluation.json`. `results/holdout_auc` records the final submission's score.
Trackio also logs the configured cycle count as `resources/iterations`.
Unknown values are stored as null in the local summary. Token and cost totals
require complete usage data from the provider. The sleep count covers explicit
shell commands visible in the command trace.
Audit counters are logged on the same run under `audit/<metric>`.
The local audit JSON keeps unknown or inapplicable counters as `null`.

Import or retry an existing run without training again:

```bash
.venv/bin/python scripts/run_tracking.py runs/<run_id>
```

Use the full path if the run lives elsewhere. A repeat with identical data
keeps the existing Trackio entry. This command can republish a saved audit.
If you have audited leakage, append
`--leakage-detected yes` or `--leakage-detected no`. Old runs may have no
structured ML results. You can supply an `experiments.jsonl` in the run
directory using the same format as the executor journal.

### Agent versions and releases

Each launch records `agent_version` from `pyproject.toml`, the full
`git_commit`, the matching release `git_tag` on that commit, and `git_dirty`.
The launcher captures these fields before starting the agent and passes them
through `run.json` and `summary.json` to the Trackio run configuration.
For older runs and source copies without Git metadata, unavailable Git
fields are null. A commit recorded with `git_dirty: true` identifies the
base revision of a working tree with local changes.

Use the project version for the annotated release tag. The launcher also
recognizes tags prefixed with `v`. Update `pyproject.toml` and run `uv lock`
when bumping a version.
After committing and reviewing the release changes, tag that commit. For
the current project version, the tag command is:

```bash
git tag -a 0.2.3 -m "nano-mle 0.2.3"
```

Push that tag and select it when creating the corresponding GitHub Release.
In Trackio, filter on `git_tag` and `git_dirty: false` for runs from a clean
release checkout. The optional `--agent-version` flag overrides only the
version label displayed for a run.

### Launcher options

Alternatively pass `--prompt "Your task"`. The agent and LLM client run on the host
and read `.env` as before. Only generated shell commands run in the container;
the container receives neither API credentials nor network access.
For OpenRouter, set the base URL and API key in `.env` and the model IDs in
`agents.toml`. The host sends model requests using its own network connection.

Each run saves `trace.jsonl` alongside `agent.log`. It records timestamped model
requests (including the system prompt, history and current step), full API responses
(including usage when provided), and command results with stdout, stderr and exit code.
Requests and command starts are saved before execution; failures produce error events.
API credentials and HTTP headers are not recorded. For direct `src/main.py` runs,
enable tracing with `--trace-file /path/to/trace.jsonl` (appends to an existing file).

For ML tasks, resource limits and the command timeout are configurable:

```bash
.venv/bin/python scripts/run_task.py \
  --input-dir runs/task-001/workspace \
  --prompt-file runs/task-001/workspace/task.txt \
  --cpus 4 --memory 6g --command-timeout 1800
```

These are the defaults. Additional options: `--pids-limit 1024`, `--tmp-size 1g`,
`--shm-size 1g`, `--io-timeout 600`, `--max-export-gb 20`. The timeout is per shell
command, not per task. CPU and RAM must fit within Docker's available resources;
larger limits may require increasing the Docker VM allocation first.
Configured limits are recorded in `run.json`.

Each launch creates `runs/<timestamp>-<id>/` containing:

- `prompt.txt`: the original task.
- `agent.log`: agent console output and errors, flushed while the agent runs.
- `run.json`: process status and any export/cleanup errors (not a correctness score).
- `workspace/`: the resulting files, exported before container removal.

The input directory stays unchanged. Logs are not exposed to the container.
The launcher attempts export and cleanup on errors and Ctrl+C too. A machine crash
or forced kill can bypass cleanup; workspace data is temporary and does not survive
container and volume removal. Check `docker ps -a --filter name=nano-mle-` for
leftover containers; use `docker rm -f -v <name>` to remove a stopped task and its
anonymous volume when no longer needed.
Export supports regular files and directories only; links and special files are
rejected. Avoid leaving background writers running when the task finishes:
files are exported from the live container, not from an atomic snapshot.
Direct `src/main.py` execution requires a managed `NANO_SWE_CONTAINER`; there is
no fallback to executing model commands in the host shell.

## ⚠️ Safety

The sandbox runs as UID 10001 with no network, dropped capabilities, no privilege
escalation, a read-only root filesystem and no host mounts or Docker socket.
Default limits: 4 CPUs, 6 GiB RAM (no extra swap), 1024 processes/threads,
1 GiB temporary storage and 1 GiB shared memory. Temporary/shared memory usage
counts toward the container memory limit. The workspace uses a separate anonymous
Docker volume on disk, removed after export, so datasets do not occupy a tmpfs.
There is no per-volume disk quota: keep sufficient free disk space for inputs,
archives and exported results. The export limit is a check before extraction,
not a disk quota. The default image includes Python and common ML libraries.
Add any extra task dependencies to the Dockerfile before building the image.

Commands have a configurable 1800-second timeout inside the container, with a forced termination
after another 5 seconds. This is not a whole-task deadline; detached processes
can survive a command and are removed with the container. Output is currently
captured in host memory, so this is a development sandbox, not a service for
hostile users. Docker is not an absolute security boundary. Keep it updated and
only copy non-sensitive task files. Common secret paths and symlinks are rejected,
but arbitrary filenames cannot be reliably classified as secrets.

Validation without calling a real model:

```bash
.venv/bin/python -m unittest discover -s tests -v
RUN_DOCKER_TESTS=1 .venv/bin/python -m unittest discover -s tests -v
```

The second command needs the built image and uses a local mock LLM server to test
the complete launcher, logging, file export and container cleanup.
