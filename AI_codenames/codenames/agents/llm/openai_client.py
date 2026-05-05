import datetime as _dt
import os
import random
import re
import time
import warnings
from typing import Any

# OpenAI models that reject a custom ``temperature`` parameter and only
# accept the server-side default (currently 1). When the caller passes any
# other value for one of these models we emit a warning once and silently
# omit the parameter so the request still succeeds.
FIXED_TEMPERATURE_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-5",
    "o1",
    "o3",
    "o4",
)

RATE_LIMIT_MAX_RETRIES: int = 12
RATE_LIMIT_BASE_DELAY: float = 2.0
RATE_LIMIT_MAX_DELAY: float = 120.0

# e-Infra 429 messages embed a UTC reset timestamp like
# "Limit resets at: 2026-05-02 01:54:57 UTC". When present we sleep until
# that exact moment (plus a small jitter) instead of guessing.
_RESET_AT_RE = re.compile(
    r"resets at:\s*(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})\s*UTC", re.IGNORECASE
)


def _model_requires_default_temperature(model: str) -> bool:
    return any(model.startswith(prefix) for prefix in FIXED_TEMPERATURE_MODEL_PREFIXES)


def _parse_reset_timestamp(message: str) -> _dt.datetime | None:
    match = _RESET_AT_RE.search(message)
    if match is None:
        return None
    try:
        ts = _dt.datetime.strptime(f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return ts.replace(tzinfo=_dt.timezone.utc)


def _delay_for(attempt: int, exc: Exception) -> float:
    """Pick a sleep duration: prefer the server-supplied reset timestamp, else
    exponential backoff with jitter, capped at RATE_LIMIT_MAX_DELAY."""
    reset_at = _parse_reset_timestamp(str(exc))
    if reset_at is not None:
        seconds_until = (reset_at - _dt.datetime.now(_dt.timezone.utc)).total_seconds()
        if seconds_until > 0:
            return min(seconds_until + random.uniform(0.5, 2.0), RATE_LIMIT_MAX_DELAY)
    return float(
        min(
            RATE_LIMIT_BASE_DELAY * (2**attempt) + random.uniform(0, 0.5),
            RATE_LIMIT_MAX_DELAY,
        )
    )


class OpenAIClient:
    """Thin wrapper around ``openai.OpenAI`` implementing :class:`LLMClient`."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for the LLM agent. "
                "Install it with: uv sync --extra llm"
            ) from exc

        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"{api_key_env} is not set. Add it to your .env file "
                "(see .env.example) or export it in your shell."
            )
        client_kwargs: dict[str, Any] = {"api_key": key}
        if base_url is not None:
            client_kwargs["base_url"] = base_url
        self._client: Any = OpenAI(**client_kwargs)
        self._warned_models: set[str] = set()

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float | None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if temperature is not None:
            if _model_requires_default_temperature(model):
                if model not in self._warned_models:
                    warnings.warn(
                        f"Model {model!r} only supports the default temperature (1); "
                        f"ignoring configured temperature={temperature}.",
                        stacklevel=2,
                    )
                    self._warned_models.add(model)
            else:
                kwargs["temperature"] = temperature
        from openai import (  # noqa: PLC0415
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )

        retriable = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
        last_exc: Exception | None = None
        for attempt in range(RATE_LIMIT_MAX_RETRIES):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except retriable as exc:
                last_exc = exc
                time.sleep(_delay_for(attempt, exc))
        else:
            assert last_exc is not None
            raise last_exc

        content: str | None = response.choices[0].message.content
        if content is None:
            raise RuntimeError("OpenAI returned an empty response.")
        return content
