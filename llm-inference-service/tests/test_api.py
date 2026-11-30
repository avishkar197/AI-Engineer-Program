import json

import pytest

from app.core.errors import APIError
from app.core.limits import ConcurrencyLimiter
from tests.conftest import AUTH

CHAT = {"messages": [{"role": "user", "content": "Hello there"}], "max_tokens": 50}


# ---------------------------------------------------------------- ops
def test_liveness_and_readiness(client):
    assert client.get("/health/live").status_code == 200
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json()["model"] == "test-model"


def test_request_id_is_echoed(client):
    r = client.get("/health/live", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"


def test_metrics_exposed(client):
    client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
    body = client.get("/metrics").text
    assert "llm_requests_total" in body
    assert "llm_time_to_first_token_seconds" in body


# ---------------------------------------------------------------- auth
def test_missing_api_key_is_401(client):
    r = client.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"


def test_wrong_api_key_is_401(client):
    r = client.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


# ---------------------------------------------------------------- chat
def test_chat_completion(client):
    r = client.post("/v1/chat/completions", json=CHAT, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "test-model"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "mock response" in body["choices"][0]["message"]["content"]
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_chat_respects_max_tokens(client):
    r = client.post("/v1/chat/completions", json={**CHAT, "max_tokens": 3}, headers=AUTH)
    body = r.json()
    assert body["usage"]["completion_tokens"] == 3
    assert body["choices"][0]["finish_reason"] == "length"


def test_chat_stop_sequence(client):
    r = client.post("/v1/chat/completions", json={**CHAT, "stop": ["Your"]}, headers=AUTH)
    content = r.json()["choices"][0]["message"]["content"]
    assert "Your" not in content
    assert r.json()["choices"][0]["finish_reason"] == "stop"


def test_chat_streaming(client):
    with client.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=AUTH) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]

    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert chunks[-1]["usage"]["completion_tokens"] > 0
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.startswith("This is a mock response")


# ---------------------------------------------------------------- completions
def test_text_completion(client):
    r = client.post("/v1/completions", json={"prompt": "Once upon a time"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["object"] == "text_completion"
    assert r.json()["choices"][0]["text"]


def test_text_completion_streaming(client):
    with client.stream("POST", "/v1/completions", json={"prompt": "hi", "stream": True}, headers=AUTH) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"


def test_list_models(client):
    r = client.get("/v1/models", headers=AUTH)
    assert r.json()["data"][0]["id"] == "test-model"


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "payload",
    [
        {"messages": []},
        {"messages": [{"role": "robot", "content": "hi"}]},
        {**CHAT, "temperature": 5},
        {**CHAT, "top_p": 0},
        {**CHAT, "stop": ["a", "b", "c", "d", "e"]},
    ],
)
def test_invalid_payloads_are_422(client, payload):
    r = client.post("/v1/chat/completions", json=payload, headers=AUTH)
    assert r.status_code == 422
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_max_tokens_over_limit_is_400(client):
    r = client.post("/v1/chat/completions", json={**CHAT, "max_tokens": 999_999}, headers=AUTH)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "max_tokens_exceeded"


def test_unknown_model_is_404(client):
    r = client.post("/v1/chat/completions", json={**CHAT, "model": "gpt-99"}, headers=AUTH)
    assert r.status_code == 404


# ---------------------------------------------------------------- traffic control
def test_rate_limit(client_factory):
    c = client_factory(rate_limit_per_minute=2)
    codes = [c.post("/v1/chat/completions", json=CHAT, headers=AUTH).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_concurrency_limiter_sheds_load():
    limiter = ConcurrencyLimiter(max_concurrent=1)
    slot = limiter.acquire()
    with pytest.raises(APIError) as exc:
        limiter.acquire()
    assert exc.value.status_code == 503
    slot.release()
    slot.release()  # idempotent
    assert limiter.in_flight == 0
    limiter.acquire()


def test_timeout_returns_504(client_factory):
    c = client_factory(request_timeout_seconds=0.05, mock_token_delay_ms=100)
    r = c.post("/v1/chat/completions", json=CHAT, headers=AUTH)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "generation_timeout"
