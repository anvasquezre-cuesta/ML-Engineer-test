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

Structured output: when the caller passes a ``ResponseSchema`` and it is
enabled, the request carries ``output_config.format`` of type
``json_schema``, so the API constrains the reply to that structure.
"""

from typing import Any

import anthropic

from app.domain.errors import LlmUnavailableError
from app.domain.models import LlmReply, ResponseSchema


class AnthropicLlmClient:
    """Calls the Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        structured_output: bool,
    ) -> None:
        """Configure the client; no request is made here.

        Args:
            api_key: the Anthropic API key.
            model: the model id.
            timeout_seconds: longest wait for one attempt.
            max_retries: retries after a transient failure.
            max_output_tokens: longest reply, including the model's thinking.
            structured_output: send the response schema to the API when the
                caller gives one.
        """
        self._client = anthropic.Anthropic(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._structured_output = structured_output

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        """Return the model's reply and the token counts the API reports.

        Raises:
            LlmUnavailableError: if the API fails after the retries, rejects
                the request, or stops at the output token limit.
        """
        optional_arguments: dict[str, Any] = {}
        if response_schema is not None and self._structured_output:
            optional_arguments["output_config"] = {
                "format": {"type": "json_schema", "schema": dict(response_schema.json_schema)}
            }

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_output_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                **optional_arguments,
            )
        except anthropic.APIError as error:
            raise LlmUnavailableError(
                f"The language model did not answer ({type(error).__name__})"
            ) from error

        # A reply cut at the token limit is incomplete (and, for JSON, unreadable).
        if response.stop_reason == "max_tokens":
            raise LlmUnavailableError(
                "The language model ran out of output tokens before finishing; "
                "raise DOCINT_LLM_MAX_OUTPUT_TOKENS"
            )
        # A reply is a list of content blocks (thinking, text...); the answer is
        # the text.
        text = "".join(block.text for block in response.content if block.type == "text")
        return LlmReply(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
