from collections.abc import Callable
from time import sleep

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam


def make_chat(
    model_name: str,
    client: OpenAI,
    max_tokens: int = 8192,
    reasoning_effort: str = "high",
    trace: Callable | None = None,
    *,
    provider: dict | None = None,
    max_empty_response_retry_delay_seconds: int | None = None,
    max_attempts: int = 10,
) -> Callable[[list[ChatCompletionMessageParam]], str]:
    if max_empty_response_retry_delay_seconds is not None and (
        type(max_empty_response_retry_delay_seconds) is not int or max_empty_response_retry_delay_seconds < 1
    ):
        raise ValueError("max_empty_response_retry_delay_seconds должен быть положительным целым")
    routing = {"provider": provider} if provider is not None else {}
    step = 0

    def chat(messages: list[ChatCompletionMessageParam]) -> str:
        nonlocal step
        step += 1
        request = dict(model=model_name, messages=messages, temperature=0.2, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
        recorded_request = {**request, **routing}
        api_request = {**request, "extra_body": routing} if routing else request
        for attempt in range(1, max_attempts + 1):
            if trace:
                trace("model_request", step=step, attempt=attempt, attempt_limit=max_attempts, request=recorded_request)
            try:
                completion = client.chat.completions.create(**api_request)
            except Exception as exc:
                if trace:
                    trace("model_error", step=step, attempt=attempt, error_type=type(exc).__name__, error=str(exc))
                raise
            if trace:
                trace("model_response", step=step, attempt=attempt, response=completion.model_dump(mode="json"))
            content = completion.choices[0].message.content if completion.choices else None
            if content is not None and content.strip():
                return content

            if attempt == max_attempts:
                error = f"Модель вернула пустой ответ на шаге {step}"
                if max_attempts > 1:
                    error += f" во всех {max_attempts} попытках"
                if trace:
                    trace(
                        "model_error", step=step, attempt=attempt, error_type="RuntimeError", error=error,
                        reason="empty_response_limit",
                    )
                raise RuntimeError(error)

            delay = 2 ** attempt
            if max_empty_response_retry_delay_seconds is not None:
                delay = min(delay, max_empty_response_retry_delay_seconds)
            print(
                f"Шаг {step}: пустой ответ модели (попытка {attempt}/{max_attempts}). "
                f"Повтор через {delay} с…",
                flush=True,
            )
            if trace:
                trace("model_retry", step=step, attempt=attempt, reason="empty_response", delay_seconds=delay)
            sleep(delay)

    return chat
