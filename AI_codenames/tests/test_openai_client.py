"""Tests for the OpenAI client temperature-compatibility guard."""

from typing import Any

import pytest

from codenames.agents.llm.openai_client import (
    FIXED_TEMPERATURE_MODEL_PREFIXES,
    OpenAIClient,
)


class _StubChatCompletions:
    def __init__(self) -> None:
        self.last_kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs

        class _Msg:
            content = "ok"

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


def _make_client(monkeypatch: pytest.MonkeyPatch) -> tuple[OpenAIClient, _StubChatCompletions]:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    client = OpenAIClient()
    stub = _StubChatCompletions()
    client._client.chat.completions = stub  # type: ignore[attr-defined]
    return client, stub


class TestTemperatureGuard:
    def test_fixed_prefixes_cover_gpt5_and_reasoning(self) -> None:
        assert "gpt-5" in FIXED_TEMPERATURE_MODEL_PREFIXES
        assert "o1" in FIXED_TEMPERATURE_MODEL_PREFIXES

    def test_normal_model_passes_temperature(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, stub = _make_client(monkeypatch)
        client.complete(system="s", user="u", model="gpt-4o", temperature=0.7)
        assert stub.last_kwargs is not None
        assert stub.last_kwargs["temperature"] == 0.7

    def test_fixed_temp_model_warns_and_omits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, stub = _make_client(monkeypatch)
        with pytest.warns(UserWarning, match="only supports the default temperature"):
            client.complete(system="s", user="u", model="gpt-5-mini", temperature=0.7)
        assert stub.last_kwargs is not None
        assert "temperature" not in stub.last_kwargs

    def test_warning_emitted_once_per_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, _ = _make_client(monkeypatch)
        with pytest.warns(UserWarning):
            client.complete(system="s", user="u", model="gpt-5-mini", temperature=0.7)
        with warnings_as_errors():
            client.complete(system="s", user="u", model="gpt-5-mini", temperature=0.7)

    def test_none_temperature_is_omitted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, stub = _make_client(monkeypatch)
        client.complete(system="s", user="u", model="gpt-4o", temperature=None)
        assert stub.last_kwargs is not None
        assert "temperature" not in stub.last_kwargs


class warnings_as_errors:
    """Context manager that raises on any UserWarning so we can assert silence."""

    def __enter__(self) -> None:
        import warnings

        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("error", UserWarning)

    def __exit__(self, *exc: Any) -> None:
        self._ctx.__exit__(*exc)
