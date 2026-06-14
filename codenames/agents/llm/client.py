from typing import Protocol


class LLMClient(Protocol):
    """Minimal interface required from any LLM provider."""

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        temperature: float | None,
    ) -> str:
        """Return the model's textual response to a single-turn prompt.

        When *temperature* is ``None``, the provider's default is used (some
        newer models reject custom temperatures).
        """
        ...
