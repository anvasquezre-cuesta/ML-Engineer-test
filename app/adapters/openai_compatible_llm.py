"""LLM adapter for any OpenAI-compatible endpoint (Ollama, vLLM, OpenAI...).

Implements the ``LlmClient`` port with the official ``openai`` SDK and a
configurable base URL. The default points to a local Ollama server, so
document text never leaves the machine.

Timeouts and retries come from the SDK, configured from ``Settings``: it
retries only transient failures (connection errors, timeouts, 408, 409, 429
and 5xx responses) with exponential backoff. Anything still failing becomes
``LlmUnavailableError``.

Structured output: when the caller passes a ``ResponseSchema`` and it is
enabled, the request carries ``response_format`` of type ``json_schema`` with
``strict`` set, so the server constrains generation to that structure
(OpenAI, Ollama and vLLM support it). Servers without it can run with
``DOCINT_LLM_STRUCTURED_OUTPUT=false``; the caller validates the reply anyway.
"""

from typing import Any

import openai

from app.domain.errors import LlmUnavailableError
from app.domain.models import LlmReply, ResponseSchema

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
        output_limit_field: str,
        temperature: float,
        structured_output: bool,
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
            output_limit_field: the request field that carries that limit,
                ``"max_tokens"`` (Ollama, vLLM) or ``"max_completion_tokens"``
                (OpenAI's recent models, which reject the older name).
            temperature: sampling temperature; 0 gives the most repeatable answers.
            structured_output: send the response schema to the server when
                the caller gives one.
        """
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key or PLACEHOLDER_API_KEY,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._output_limit_field = output_limit_field
        self._temperature = temperature
        self._structured_output = structured_output

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        response_schema: ResponseSchema | None = None,
    ) -> LlmReply:
        """Return the model's reply and the token counts the server reports.

        Raises:
            LlmUnavailableError: if the endpoint fails after the retries,
                rejects the request, returns no choice, or stops at the
                output token limit.
        """
        # The reply-length limit goes under the field name this server reads.
        optional_arguments: dict[str, Any] = {self._output_limit_field: self._max_output_tokens}
        if response_schema is not None and self._structured_output:
            optional_arguments["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.name,
                    "strict": True,
                    "schema": dict(response_schema.json_schema),
                },
            }

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self._temperature,
                **optional_arguments,
            )
        except openai.APIError as error:
            raise LlmUnavailableError(
                f"The language model did not answer ({type(error).__name__})"
            ) from error

        if not response.choices:
            raise LlmUnavailableError("The language model returned no answer")
        choice = response.choices[0]
        # A reply cut at the token limit is incomplete (and, for JSON, unreadable).
        if choice.finish_reason == "length":
            raise LlmUnavailableError(
                "The language model ran out of output tokens before finishing; "
                "raise DOCINT_LLM_MAX_OUTPUT_TOKENS"
            )

        usage = response.usage
        return LlmReply(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )
