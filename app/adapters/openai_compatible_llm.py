"""LLM adapter for any OpenAI-compatible endpoint (Ollama, vLLM, OpenAI...).

Implements the ``LlmClient`` port with the official ``openai`` SDK and a
configurable base URL. The default points to a local Ollama server, so
document text never leaves the machine.

Timeouts and retries come from the SDK, configured from ``Settings``: it
retries only transient failures (connection errors, timeouts, 408, 409, 429
and 5xx responses) with exponential backoff. Anything still failing becomes
``LlmUnavailableError``.
"""

import openai

from app.domain.errors import LlmUnavailableError

# The SDK requires a key; local servers such as Ollama ignore it. A real
# OpenAI endpoint would reject it with 401, which surfaces as unavailable.
PLACEHOLDER_API_KEY = "not-needed"


class OpenAiCompatibleLlmClient:
    """Calls a chat-completions endpoint."""

    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        temperature: float,
    ) -> None:
        """Configure the client; no request is made here.

        Args:
            base_url: the endpoint, e.g. ``http://localhost:11434/v1``; ``None``
                means OpenAI's own API.
            api_key: the key, or ``None`` for servers that need none.
            model: the model name on that endpoint.
            timeout_seconds: longest wait for one attempt.
            max_retries: retries after a transient failure.
            max_output_tokens: longest reply.
            temperature: sampling temperature; 0 gives the most repeatable answers.
        """
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key or PLACEHOLDER_API_KEY,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply.

        Raises:
            LlmUnavailableError: if the endpoint fails after the retries, or
                rejects the request.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                # "max_tokens" rather than "max_completion_tokens": it is the
                # field every OpenAI-compatible server understands.
                max_tokens=self._max_output_tokens,
                temperature=self._temperature,
            )
        except openai.APIError as error:
            raise LlmUnavailableError(
                f"The language model did not answer ({type(error).__name__})"
            ) from error

        return response.choices[0].message.content or ""
