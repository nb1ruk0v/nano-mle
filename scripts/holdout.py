"""Prepare local benchmark inputs and score submissions on the host."""

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ml_metrics import BINARY_TARGETS as TARGETS
from ml_metrics import binary_label, prediction_value, read_column, roc_auc, sha256

REPO = Path(__file__).resolve().parents[1]
SPLIT_NAME = "holdout-v1"
FRACTION = 0.15
SEED = 42
INPUT_FILES = {"train.csv", "test.csv", "sample_submission.csv", "task.txt"}


@dataclass(frozen=True)
class HoldoutSplit:
    root: Path
    version: str
    target: str
    rows: int
    targets_sha256: str

    @property
    def input_dir(self) -> Path:
        return self.root / "input"

    @property
    def targets_file(self) -> Path:
        return self.root / "private" / "holdout_targets.csv"


def stratified_indices(labels: list[int]) -> set[int]:
    negatives, positives = [], []
    for index, label in enumerate(labels):
        (positives if label else negatives).append(index)
    if min(len(negatives), len(positives)) < 2:
        raise ValueError("В исходной выборке нужны минимум две строки каждого класса")

    size = max(2, math.ceil(len(labels) * FRACTION))
    # Keep both classes in both partitions, including for small inputs.
    min_positives = max(1, size - len(negatives) + 1)
    max_positives = min(size - 1, len(positives) - 1)
    positive_count = min(max_positives, max(min_positives, round(size * len(positives) / len(labels))))
    rng = random.Random(SEED)
    return set(rng.sample(positives, positive_count) + rng.sample(negatives, size - positive_count))


def prepare_split(source: Path, destination: Path, *, task: str, target: str) -> None:
    if destination.exists():
        raise FileExistsError(f"Разбиение уже существует: {destination}")
    train = source / "train.csv"
    source_digest = sha256(train)
    ids = set()
    labels = []
    with train.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader, [])
        if len(set(columns)) != len(columns) or not {"id", target}.issubset(columns):
            raise ValueError(f"{train.name}: нужны уникальные колонки, включая id и {target}")
        id_index, target_index = columns.index("id"), columns.index(target)
        for line, row in enumerate(reader, start=2):
            if len(row) != len(columns) or not row[id_index].strip() or row[id_index] in ids:
                raise ValueError(f"{train.name}: неверное число колонок, пустой или повторный id в строке {line}")
            ids.add(row[id_index])
            labels.append(binary_label(row[target_index]))

    selected = stratified_indices(labels)
    prompt = (source / "task.txt").read_text(encoding="utf-8").rstrip()
    prompt += (
        "\n\n## Формат итогового результата\n\n"
        "В test.csv находятся признаки фиксированной отложенной выборки без меток. "
        "Выбирай модель по валидации на train.csv. "
        "Промежуточные предсказания сохраняй под отдельными именами, например submission_iter1.csv. "
        "После последней итерации сохрани итоговые предсказания в /workspace/submission.csv "
        f"по шаблону sample_submission.csv. Колонки id и {target} должны содержать "
        "идентификатор и вероятность положительного класса от 0 до 1. "
        "Предскажи ровно один раз для каждого id из test.csv.\n"
    )
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "split"
        public = staging / "input"
        public.mkdir(parents=True)
        private = staging / "private"
        private.mkdir(mode=0o700)
        targets = private / "holdout_targets.csv"
        with (
            train.open(encoding="utf-8-sig", newline="") as source_stream,
            (public / "train.csv").open("w", encoding="utf-8", newline="") as train_stream,
            (public / "test.csv").open("w", encoding="utf-8", newline="") as test_stream,
            (public / "sample_submission.csv").open("w", encoding="utf-8", newline="") as sample_stream,
            targets.open("w", encoding="utf-8", newline="") as target_stream,
        ):
            targets.chmod(0o600)
            reader = csv.reader(source_stream, strict=True)
            next(reader)
            train_writer = csv.writer(train_stream)
            test_writer = csv.writer(test_stream)
            sample_writer = csv.writer(sample_stream)
            target_writer = csv.writer(target_stream)
            train_writer.writerow(columns)
            test_writer.writerow(columns[:target_index] + columns[target_index + 1 :])
            sample_writer.writerow(["id", target])
            target_writer.writerow(["id", target])
            for index, row in enumerate(reader):
                if index in selected:
                    test_writer.writerow(row[:target_index] + row[target_index + 1 :])
                    sample_writer.writerow([row[id_index], 0])
                    target_writer.writerow([row[id_index], labels[index]])
                else:
                    train_writer.writerow(row)
        if sha256(train) != source_digest:
            raise ValueError(f"{train.name} изменился во время подготовки разбиения")
        (public / "task.txt").write_text(prompt, encoding="utf-8")
        manifest = {
            "version": f"{task}-{SPLIT_NAME}",
            "target": target,
            "seed": SEED,
            "fraction": FRACTION,
            "train_rows": len(labels) - len(selected),
            "holdout_rows": len(selected),
            "source_train_sha256": source_digest,
            "input_sha256": {name: sha256(public / name) for name in sorted(INPUT_FILES)},
            "targets_sha256": sha256(targets),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)


def load_split(root: Path) -> HoldoutSplit:
    root = root.resolve(strict=True)
    if any((root / name).is_symlink() for name in ("input", "private", "manifest.json")):
        raise ValueError("Каталоги и манифест holdout должны быть обычными файлами и каталогами")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    split = HoldoutSplit(
        root, manifest["version"], manifest["target"], manifest["holdout_rows"], manifest["targets_sha256"]
    )
    expected = manifest["input_sha256"]
    if set(expected) != INPUT_FILES or {path.name for path in split.input_dir.iterdir()} != INPUT_FILES:
        raise ValueError("В input должны быть только train.csv, test.csv, sample_submission.csv и task.txt")
    for name in sorted(INPUT_FILES):
        path = split.input_dir / name
        if path.is_symlink() or not path.is_file() or sha256(path) != expected[name]:
            raise ValueError(f"Входной файл holdout изменён: {name}")
    targets = split.targets_file
    if targets.is_symlink() or not targets.is_file() or sha256(targets) != split.targets_sha256:
        raise ValueError("Приватные метки отсутствуют или изменены")
    return split


def read_values(path: Path, target: str, parse_value) -> dict:
    return read_column(path, "id", target, parse_value, exact_schema=True)


def probability(value: str) -> float:
    return prediction_value(value, probability=True)


def score_submission(split: HoldoutSplit, submission: Path) -> float:
    scores = read_values(submission, split.target, probability)
    if sha256(split.targets_file) != split.targets_sha256:
        raise ValueError("Приватные метки изменились после запуска")
    labels = read_values(split.targets_file, split.target, binary_label)
    if len(labels) != split.rows:
        raise ValueError("Число приватных меток не соответствует манифесту")
    if scores.keys() != labels.keys():
        missing = len(labels.keys() - scores.keys())
        extra = len(scores.keys() - labels.keys())
        raise ValueError(f"Набор id в {submission.name} отличается от holdout: пропущено {missing}, лишних {extra}")

    value = roc_auc((score, labels[row_id]) for row_id, score in scores.items())
    if value is None:
        raise ValueError("Для ROC-AUC нужны оба класса")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=TARGETS)
    args = parser.parse_args()
    for task in args.tasks:
        task_dir = REPO / "runs" / task
        destination = task_dir / SPLIT_NAME
        try:
            prepare_split(task_dir / "workspace", destination, task=task, target=TARGETS[task])
            split = load_split(destination)
        except (OSError, ValueError, csv.Error) as exc:
            parser.exit(1, f"{task}: {exc}\n")
        print(f"{split.version}: {split.rows} holdout rows in {destination}")


if __name__ == "__main__":
    main()
