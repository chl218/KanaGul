import json

import httpx
import pytest

from audio_tool.translate.ollama_client import OllamaClient, OllamaUnavailable


def make_client(handler) -> OllamaClient:
    return OllamaClient("http://localhost:11434", transport=httpx.MockTransport(handler))


def test_chat_json_payload():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"ok":1}'}})

    out = make_client(handler).chat_json("m1", "sys", "usr")
    assert out == '{"ok":1}'
    assert seen["url"] == "http://localhost:11434/api/chat"
    body = seen["body"]
    assert body["model"] == "m1"
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["stream"] is False
    assert body["think"] is False
    assert body["format"] == "json"
    assert body["options"] == {"temperature": 0.2}


def test_chat_json_schema_goes_in_format_field():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "{}"}})

    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    make_client(handler).chat_json("m", "s", "u", temperature=0.1, schema=schema)
    assert seen["body"]["format"] == schema
    assert seen["body"]["options"] == {"temperature": 0.1}


def test_chat_json_connection_error_raises_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailable):
        make_client(handler).chat_json("m", "s", "u")


def test_chat_json_timeout_raises_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(OllamaUnavailable):
        make_client(handler).chat_json("m", "s", "u")


def test_chat_json_http_5xx_raises_unavailable():
    with pytest.raises(OllamaUnavailable):
        make_client(lambda r: httpx.Response(503, text="busy")).chat_json("m", "s", "u")


def test_chat_json_malformed_body_raises_unavailable():
    with pytest.raises(OllamaUnavailable):
        make_client(lambda r: httpx.Response(200, json={"nope": 1})).chat_json("m", "s", "u")


def test_list_models():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "a:1b", "size": 100}, {"name": "b", "size": 7}]})

    assert make_client(handler).list_models() == {"a:1b": 100, "b": 7}


def test_unload_sends_keep_alive_zero():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    make_client(handler).unload("m1")
    assert seen == {"path": "/api/generate", "body": {"model": "m1", "keep_alive": 0}}


def test_proxy_environment_is_ignored(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:9")
    client = OllamaClient("http://localhost:11434")
    assert client._http.trust_env is False
