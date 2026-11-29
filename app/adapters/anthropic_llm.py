"""LLM adapter for Anthropic's Messages API.

Implements the ``LlmClient`` port with the official ``anthropic`` SDK. Using
it sends the excerpts to an external API, so it is opt-in (``DOCINT_LLM_PROVIDER
=anthropic``); the default is a local OpenAI-compatible server.

Timeouts and retries come from the SDK, configured from ``Settings``: it
retries only transient failures (connection errors, timeouts, 408, 409, 429
and 5xx responses) with exponential backoff. Anything still failing becomes
``LlmUnavailableError``.

Two differences from the OpenAI-compatible adapter, both from the current
Messages API:

- No ``temperature``: the API no longer accepts sampling parameters, so
  ``DOCINT_LLM_TEMPERATURE`` does not apply here.
- Current Anthropic models think before answering, and those tokens count
  towards ``max_tokens``; set ``DOCINT_LLM_MAX_OUTPUT_TOKENS`` generously
  (for example 4096) when using this provider. A reply cut off before any
  text is reported as unavailable rather than returned empty.
"""

import anthropic

from app.domain.errors import LlmUnavailableError


class AnthropicLlmClient:
    """Calls the Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
    ) -> None:
        """Configure the client; no request is made here.

        Args:
            api_key: the Anthropic API key.
            model: the model id.
            timeout_seconds: longest wait for one attempt.
            max_retries: retries after a transient failure.
            max_output_tokens: longest reply, including the model's thinking.
        """
        self._client = anthropic.Anthropic(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply.

        Raises:
            LlmUnavailableError: if the API fails after the retries, or
                rejects the request.
        """
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_output_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except anthropic.APIError as error:
            raise LlmUnavailableError(
                f"The language model did not answer ({type(error).__name__})"
            ) from error

        # A reply is a list of content blocks (thinking, text...); the answer is
        # the text.
        answer = "".join(block.text for block in response.content if block.type == "text")
        if not answer and response.stop_reason == "max_tokens":
            raise LlmUnavailableError(
                "The language model ran out of output tokens before answering; "
                "raise DOCINT_LLM_MAX_OUTPUT_TOKENS"
            )
        return answer
