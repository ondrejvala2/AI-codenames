import os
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


def _model_requires_default_temperature(model: str) -> bool:
    return any(model.startswith(prefix) for prefix in FIXED_TEMPERATURE_MODEL_PREFIXES)


class OpenAIClient:
    """Thin wrapper around ``openai.OpenAI`` implementing :class:`LLMClient`."""

    def __init__(self, api_key: str | None = None) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for the LLM agent. "
                "Install it with: uv sync --extra llm"
            ) from exc

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your .env file "
                "(see .env.example) or export it in your shell."
            )
        self._client: Any = OpenAI(api_key=key)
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
        response = self._client.chat.completions.create(**kwargs)
        content: str | None = response.choices[0].message.content
        if content is None:
            raise RuntimeError("OpenAI returned an empty response.")
        return content
