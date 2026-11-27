import json

from app.schemas.chat import ChatMessage, Usage
from app.services import llm_services


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_security_headers(client):
    r = client.get("/api/v1/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert "x-request-id" in r.headers


def test_chat_requires_login(client):
    assert client.post("/api/v1/chat", json={"message": "hi"}).status_code == 401


def test_chat_success(client, alice, monkeypatch):
    async def fake(user_message, **kwargs):
        return llm_services.LLMResult(f"echo: {user_message}", Usage(prompt_tokens=1, output_tokens=2, total_tokens=3))

    monkeypatch.setattr(llm_services, "generate_ai_response", fake)
    r = client.post("/api/v1/chat", json={"message": "hi"}, headers=alice)
    assert r.status_code == 200
    assert r.json()["reply"] == "echo: hi"
    assert r.json()["usage"]["total_tokens"] == 3


def test_chat_validation(client, alice):
    assert client.post("/api/v1/chat", json={"message": ""}, headers=alice).status_code == 422
    assert client.post("/api/v1/chat", json={"message": "hi", "temperature": 5}, headers=alice).status_code == 422


def test_chat_llm_error_is_502(client, alice, monkeypatch):
    async def boom(user_message, **kwargs):
        raise llm_services.LLMError("down")

    monkeypatch.setattr(llm_services, "generate_ai_response", boom)
    assert client.post("/api/v1/chat", json={"message": "hi"}, headers=alice).status_code == 502


def test_trim_history():
    h = [ChatMessage(role="user", content=str(i)) for i in range(50)]
    assert len(llm_services.trim_history(h)) == 20
    assert llm_services.trim_history(h)[-1].content == "49"


def test_chat_stream(client, alice, monkeypatch):
    async def fake_stream(user_message, **kwargs):
        yield "Hel"
        yield "lo"
        yield Usage(prompt_tokens=1, output_tokens=2, total_tokens=3)

    monkeypatch.setattr(llm_services, "stream_ai_response", fake_stream)
    r = client.post("/api/v1/chat/stream", json={"message": "hi"}, headers=alice)
    events = [json.loads(line) for line in r.text.splitlines()]
    assert [e["type"] for e in events] == ["token", "token", "usage"]


def test_chat_stream_error_event(client, alice, monkeypatch):
    async def bad(user_message, **kwargs):
        raise llm_services.LLMError("down")
        yield

    monkeypatch.setattr(llm_services, "stream_ai_response", bad)
    r = client.post("/api/v1/chat/stream", json={"message": "hi"}, headers=alice)
    assert json.loads(r.text.splitlines()[0])["type"] == "error"


def test_structured_output(client, alice, monkeypatch):
    from app.services.structured import SentimentResult

    async def fake(prompt, schema, system_prompt=None, **kw):
        return SentimentResult(sentiment="mixed", confidence=0.8, key_phrases=["crash"], reasoning="x"), Usage(
            prompt_tokens=1, output_tokens=1, total_tokens=2
        )

    monkeypatch.setattr(llm_services, "generate_structured", fake)
    r = client.post("/api/v1/structured/run", json={"preset": "sentiment", "text": "nice but crashes"}, headers=alice)
    assert r.status_code == 200
    assert r.json()["result"]["sentiment"] == "mixed"
    assert client.post("/api/v1/structured/run", json={"preset": "nope", "text": "x"}, headers=alice).status_code == 404
