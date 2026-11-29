"""Tests for the LLM adapters, with the HTTP layer replaced by ``httpx.MockTransport``.

The real SDKs run (request building, retries, error types); only the network
is simulated, so no request leaves the machine. The ``openai`` SDK is built
on ``httpx``; the ``anthropic`` SDK on its successor package ``httpx2``, which
has the same API, so each gets a mock transport from its own package.
"""

import json
from collections.abc import Callable

import anthropic
import httpx
import httpx2
import openai
import pytest

from app.adapters.anthropic_llm import AnthropicLlmClient
from app.adapters.openai_compatible_llm import OpenAiCompatibleLlmClient
from app.adapters.unconfigured_llm import UnconfiguredLlmClient
from app.config import Settings
from app.container import build_llm_client
from app.domain.errors import LlmUnavailableError

Handler = Callable[[httpx.Request], httpx.Response]
Handler2 = Callable[[httpx2.Request], httpx2.Response]

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Robert Chen."},
            "finish_reason": "stop",
        }
    ],
}

ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [{"type": "text", "text": "Robert Chen."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 3},
}


class RecordingHandler:
    """Answers every request with the given responses in turn; records the requests.

    Works with ``httpx`` and ``httpx2`` responses alike.
    """

    def __init__(self, *responses) -> None:  # noqa: ANN002
        self.requests: list = []
        self._responses = list(responses)

    def __call__(self, request):  # noqa: ANN001, ANN204
        self.requests.append(request)
        return self._responses.pop(0)


def openai_client(handler: Handler, max_retries: int = 0) -> OpenAiCompatibleLlmClient:
    client = OpenAiCompatibleLlmClient(
        base_url="http://llm.test/v1",
        api_key=None,
        model="test-model",
        timeout_seconds=5,
        max_retries=max_retries,
        max_output_tokens=100,
        temperature=0.0,
    )
    client._client = openai.OpenAI(
        base_url="http://llm.test/v1",
        api_key="not-needed",
        max_retries=max_retries,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return client


def anthropic_client(handler: Handler2, max_retries: int = 0) -> AnthropicLlmClient:
    client = AnthropicLlmClient(
        api_key="test-key",
        model="test-model",
        timeout_seconds=5,
        max_retries=max_retries,
        max_output_tokens=100,
    )
    client._client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=max_retries,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return client


# --- OpenAI-compatible ---


def test_openai_compatible_sends_rules_and_prompt_and_returns_the_reply() -> None:
    handler = RecordingHandler(httpx.Response(200, json=OPENAI_REPLY))

    reply = openai_client(handler).complete("the rules", "the excerpts and question")

    assert reply == "Robert Chen."
    body = json.loads(handler.requests[0].content)
    assert body["model"] == "test-model"
    assert body["messages"] == [
        {"role": "system", "content": "the rules"},
        {"role": "user", "content": "the excerpts and question"},
    ]
    assert body["max_tokens"] == 100
    assert body["temperature"] == 0.0


def test_openai_compatible_retries_a_server_error_then_succeeds() -> None:
    handler = RecordingHandler(
        httpx.Response(500, json={"error": {"message": "overloaded"}}),
        httpx.Response(200, json=OPENAI_REPLY),
    )

    assert openai_client(handler, max_retries=1).complete("r", "p") == "Robert Chen."
    assert len(handler.requests) == 2


def test_openai_compatible_does_not_retry_a_rejected_key() -> None:
    handler = RecordingHandler(httpx.Response(401, json={"error": {"message": "bad key"}}))

    with pytest.raises(LlmUnavailableError, match="AuthenticationError"):
        openai_client(handler, max_retries=2).complete("r", "p")
    assert len(handler.requests) == 1


def test_openai_compatible_connection_failure_becomes_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LlmUnavailableError, match="APIConnectionError"):
        openai_client(refuse).complete("r", "p")


# --- Anthropic ---


def test_anthropic_sends_system_and_user_and_returns_the_text() -> None:
    handler = RecordingHandler(httpx2.Response(200, json=ANTHROPIC_REPLY))

    reply = anthropic_client(handler).complete("the rules", "the excerpts and question")

    assert reply == "Robert Chen."
    body = json.loads(handler.requests[0].content)
    assert body["system"] == "the rules"
    assert body["messages"] == [{"role": "user", "content": "the excerpts and question"}]
    assert body["max_tokens"] == 100
    assert "temperature" not in body  # The current API rejects sampling parameters.


def test_anthropic_reads_only_the_text_blocks() -> None:
    reply = {
        **ANTHROPIC_REPLY,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Robert Chen."},
        ],
    }

    answer = anthropic_client(RecordingHandler(httpx2.Response(200, json=reply))).complete("r", "p")

    assert answer == "Robert Chen."


def test_anthropic_reply_cut_off_before_any_text_becomes_unavailable() -> None:
    reply = {**ANTHROPIC_REPLY, "content": [], "stop_reason": "max_tokens"}

    with pytest.raises(LlmUnavailableError, match="DOCINT_LLM_MAX_OUTPUT_TOKENS"):
        anthropic_client(RecordingHandler(httpx2.Response(200, json=reply))).complete("r", "p")


def test_anthropic_rate_limit_after_retries_becomes_unavailable() -> None:
    rate_limited = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    handler = RecordingHandler(
        httpx2.Response(429, json=rate_limited, headers={"retry-after": "0"}),
        httpx2.Response(429, json=rate_limited, headers={"retry-after": "0"}),
    )

    with pytest.raises(LlmUnavailableError, match="RateLimitError"):
        anthropic_client(handler, max_retries=1).complete("r", "p")
    assert len(handler.requests) == 2


# --- Choosing the client ---


def test_unconfigured_client_always_reports_unavailable() -> None:
    with pytest.raises(LlmUnavailableError, match="not configured: key missing"):
        UnconfiguredLlmClient("key missing").complete("r", "p")


@pytest.mark.parametrize(
    ("overrides", "expected_type"),
    [
        ({}, OpenAiCompatibleLlmClient),
        ({"llm_provider": "anthropic"}, UnconfiguredLlmClient),
        ({"llm_provider": "anthropic", "llm_api_key": "key"}, AnthropicLlmClient),
        ({"llm_base_url": None}, UnconfiguredLlmClient),
        ({"llm_base_url": None, "llm_api_key": "key"}, OpenAiCompatibleLlmClient),
    ],
    ids=["default-local", "anthropic-no-key", "anthropic", "openai-no-url-no-key", "openai"],
)
def test_build_llm_client_picks_the_provider(overrides: dict, expected_type: type) -> None:
    settings = Settings(_env_file=None, **overrides)

    assert isinstance(build_llm_client(settings), expected_type)
