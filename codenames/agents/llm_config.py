from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    """Configuration for the LLM-backed agent."""

    provider: str = "openai"
    spymaster_model: str = "gpt-4o-mini"
    operative_model: str = "gpt-4o-mini"
    spymaster_prompt: str | None = None
    operative_prompt: str | None = None
    max_retries: int = 3
    temperature: float | None = None
    show_reasoning: bool = False
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"


def _load_prompt(value: str | None) -> str | None:
    """Return the prompt string, or read it from disk if ``value`` starts with '@'."""
    if value is None:
        return None
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def llm_config_from_dict(data: dict[str, Any]) -> LLMConfig:
    """Parse a raw TOML dict into a validated :class:`LLMConfig`.

    Ignores unrelated keys (``agent``, ``spymaster``, ``operative``) so the
    same dict produced by the config loader can be passed directly.
    """
    allowed = {
        "provider",
        "spymaster_model",
        "operative_model",
        "spymaster_prompt",
        "operative_prompt",
        "max_retries",
        "temperature",
        "show_reasoning",
        "base_url",
        "api_key_env",
    }
    filtered = {k: v for k, v in data.items() if k in allowed}

    cfg = LLMConfig(**filtered)
    cfg.spymaster_prompt = _load_prompt(cfg.spymaster_prompt)
    cfg.operative_prompt = _load_prompt(cfg.operative_prompt)

    if cfg.provider != "openai":
        raise ValueError(
            f"Unsupported LLM provider: {cfg.provider!r}. Only 'openai' is currently supported."
        )
    if cfg.max_retries < 1:
        raise ValueError("max_retries must be >= 1.")
    return cfg
