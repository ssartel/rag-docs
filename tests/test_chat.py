"""OpenAIChatModel with the real OpenAI SDK, but without network access.

As in test_embeddings.py, httpx2.MockTransport answers the SDK's HTTP requests: the tests see
exactly what is sent and control what comes back.
"""

import json
from collections.abc import Callable

import httpx2
import pytest
from fastapi import Request
from openai import OpenAI

from rag_docs.chat import ChatError, ChatMessage, ChatReply, OpenAIChatModel, Usage
from rag_docs.core.config import Settings
from rag_docs.main import app, chat_failed

type Handler = Callable[[httpx2.Request], httpx2.Response]

BASE_URL = "https://provider.example/v1/openai"
CONVERSATION = [
    ChatMessage("system", "Answer from the sources."),
    ChatMessage("user", "How many vacation days?"),
    ChatMessage("assistant", '{"answer": "25"}'),
    ChatMessage("user", "Quote S1 word for word."),
]


def make_model(handler: Handler, *, json_mode: bool = True) -> OpenAIChatModel:
    client = OpenAI(
        api_key="test-key",
        base_url=BASE_URL,
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIChatModel(
        client, model="test-chat-model", temperature=0.0, max_tokens=300, json_mode=json_mode
    )


def chat_response(
    content: str | None,
    *,
    finish_reason: str = "stop",
    usage: dict | None = None,
    choices: bool = True,
) -> httpx2.Response:
    body: dict = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1_800_000_000,
        "model": "test-chat-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ]
        if choices
        else [],
    }
    if usage is not None:
        body["usage"] = usage
    return httpx2.Response(200, json=body)


USAGE = {"prompt_tokens": 412, "completion_tokens": 57, "total_tokens": 469}


def test_conversation_goes_to_the_configured_provider() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return chat_response("{}", usage=USAGE)

    make_model(handler).complete(CONVERSATION)

    (request,) = requests
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["messages"] == [
        {"role": "system", "content": "Answer from the sources."},
        {"role": "user", "content": "How many vacation days?"},
        {"role": "assistant", "content": '{"answer": "25"}'},
        {"role": "user", "content": "Quote S1 word for word."},
    ]
    assert (body["model"], body["temperature"], body["max_tokens"]) == ("test-chat-model", 0, 300)
    assert body["response_format"] == {"type": "json_object"}


def test_without_json_mode_the_request_has_no_response_format() -> None:
    bodies: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return chat_response("{}", usage=USAGE)

    make_model(handler, json_mode=False).complete(CONVERSATION)

    assert "response_format" not in bodies[0]


def test_reply_text_and_usage() -> None:
    text = '  ```json\n{"answer": "25 days"}\n```\n'
    model = make_model(lambda request: chat_response(text, usage=USAGE))

    reply = model.complete(CONVERSATION)

    # The text is returned as it came: finding the JSON in it is the parser's job (item 3).
    assert reply == ChatReply(text=text, usage=Usage(412, 57), truncated=False)
    assert reply.usage is not None
    assert reply.usage.total_tokens == 469
    assert model.model == "test-chat-model"


def test_reply_without_usage_has_none() -> None:
    model = make_model(lambda request: chat_response("{}"))

    assert model.complete(CONVERSATION).usage is None


def test_reply_cut_at_the_token_limit_is_truncated() -> None:
    model = make_model(
        lambda request: chat_response('{"answer": "Employees get', finish_reason="length")
    )

    reply = model.complete(CONVERSATION)

    assert (reply.text, reply.truncated) == ('{"answer": "Employees get', True)


@pytest.mark.parametrize("content", [None, "", " \n\t"], ids=["null", "empty", "whitespace"])
def test_reply_without_text_is_an_error(content: str | None) -> None:
    model = make_model(lambda request: chat_response(content, usage=USAGE))

    with pytest.raises(ChatError, match=r"empty reply \(finish_reason: stop\)$"):
        model.complete(CONVERSATION)


def test_empty_reply_at_the_token_limit_names_the_setting() -> None:
    model = make_model(lambda request: chat_response(None, finish_reason="length"))

    with pytest.raises(ChatError, match="CHAT_MAX_TOKENS is too small"):
        model.complete(CONVERSATION)


def test_reply_without_choices_is_an_error() -> None:
    model = make_model(lambda request: chat_response("{}", choices=False))

    with pytest.raises(ChatError, match="without choices"):
        model.complete(CONVERSATION)


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_http_errors_become_chat_errors(status: int) -> None:
    model = make_model(lambda request: httpx2.Response(status, json={"error": "no"}))

    with pytest.raises(ChatError, match="the chat request failed"):
        model.complete(CONVERSATION)


def test_connection_errors_become_chat_errors() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ChatError, match="the chat request failed"):
        make_model(handler).complete(CONVERSATION)


def test_empty_conversation_is_rejected_before_any_request() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError, match="no messages"):
        make_model(handler).complete([])


def test_model_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        database_url="postgresql://user:secret@db:5432/rag",
        llm_api_key="sk-test",
        llm_base_url="http://localhost:11434/v1",
        llm_timeout=12.5,
        llm_max_retries=4,
        chat_model="llama3.2",
        chat_temperature=0.3,
        chat_max_tokens=2000,
        chat_json_mode=False,
    )

    model = OpenAIChatModel.from_settings(settings)

    # The private fields are read on purpose: the SDK client cannot be swapped in here.
    assert (model.model, model._temperature, model._max_tokens, model._json_mode) == (
        "llama3.2",
        0.3,
        2000,
        False,
    )
    client = model._client
    assert str(client.base_url) == "http://localhost:11434/v1/"
    assert (client.api_key, client.timeout, client.max_retries) == ("sk-test", 12.5, 4)


def test_chat_errors_are_a_502_without_details() -> None:
    request = Request({"type": "http", "method": "POST", "path": "/ask", "headers": []})

    response = chat_failed(request, ChatError("the chat request failed: 401 invalid key"))

    assert app.exception_handlers[ChatError] is chat_failed
    assert response.status_code == 502
    assert json.loads(response.body) == {
        "detail": "the chat model provider failed, try again later"
    }
