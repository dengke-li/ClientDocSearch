import json

import httpx
import pytest

from src.models.errors import (
    ServiceUnavailableError,
    UpstreamError,
    UpstreamTimeoutError,
)
from src.services.ai.llm import OpenAICompatibleClient


def reply(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def client(handler, api_key: str | None = "secret") -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        base_url="https://llm.example.com/v1/",
        model="gpt-test",
        api_key=api_key,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_sends_an_openai_chat_completion_request():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=reply("  A summary.  "))

    assert client(handler).complete("system text", "user text") == "A summary."
    [request] = requests
    assert str(request.url) == "https://llm.example.com/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer secret"
    assert json.loads(request.content) == {
        "model": "gpt-test",
        "messages": [
            {"role": "system", "content": "system text"},
            {"role": "user", "content": "user text"},
        ],
    }


def test_no_api_key_sends_no_authorization():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Authorization" not in request.headers
        return httpx.Response(200, json=reply("ok"))

    assert client(handler, api_key=None).complete("s", "u") == "ok"


@pytest.mark.parametrize(
    ("retry_after", "expected"), [("30", 30), (None, None), ("soon", None)]
)
def test_rate_limit_is_unavailable(retry_after, expected):
    headers = {"Retry-After": retry_after} if retry_after else {}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers=headers)

    with pytest.raises(ServiceUnavailableError) as error:
        client(handler).complete("s", "u")
    assert error.value.retry_after == expected


@pytest.mark.parametrize("code", [400, 401, 404, 500, 503])
def test_http_errors_are_upstream_errors(code):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(code, text="the prompt echoed back")

    with pytest.raises(UpstreamError) as error:
        client(handler).complete("s", "u")
    assert not isinstance(error.value, UpstreamTimeoutError)
    # The upstream body (which may contain client data) is not exposed.
    assert "prompt" not in str(error.value)


def test_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(UpstreamTimeoutError):
        client(handler).complete("s", "u")


def test_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(UpstreamError):
        client(handler).complete("s", "u")


@pytest.mark.parametrize(
    "body", [b"not json", b"{}", b'{"choices": []}', json.dumps(reply("  ")).encode()]
)
def test_malformed_or_empty_reply(body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    with pytest.raises(UpstreamError):
        client(handler).complete("s", "u")
