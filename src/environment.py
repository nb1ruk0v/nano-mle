import os
import subprocess


def run(command: str, *, text: bool = True):
    container_name = os.getenv("NANO_SWE_CONTAINER")
    if not container_name:
        raise RuntimeError("Контейнер не задан. Запустите агента через scripts/run_task.py")
    timeout = int(os.getenv("NANO_SWE_COMMAND_TIMEOUT", "1800"))
    if timeout < 1:
        raise ValueError("NANO_SWE_COMMAND_TIMEOUT должен быть положительным")
    return subprocess.run(
        [
            "docker",
            "exec",
            "--workdir",
            "/workspace",
            container_name,
            "timeout",
            "--signal=TERM",
            "--kill-after=5s",
            f"{timeout}s",
            "bash",
            "-o",
            "pipefail",
            "-lc",
            command,
        ],
        capture_output=True,
        text=text,
        encoding="utf-8" if text else None,
        errors="backslashreplace" if text else None,
        timeout=timeout + 15,
    )
