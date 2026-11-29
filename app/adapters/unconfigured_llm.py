"""Stand-in LLM client used when no usable LLM is configured.

The service still starts, so extraction and ingestion keep working; only
questions fail, with a 503 that says what is missing.
"""

from app.domain.errors import LlmUnavailableError
from app.domain.models import LlmReply, ResponseSchema


class UnconfiguredLlmClient:
    """An ``LlmClient`` that always reports the LLM as unavailable."""

    def __init__(self, reason: str) -> None:
        """Store why no LLM is available.

        Args:
            reason: what is missing, e.g. ``"DOCINT_LLM_API_KEY is not set"``.
        """
        self._reason = reason

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        """Always raises.

        Raises:
            LlmUnavailableError: always, with the configured reason.
        """
        raise LlmUnavailableError(f"The language model is not configured: {self._reason}")
