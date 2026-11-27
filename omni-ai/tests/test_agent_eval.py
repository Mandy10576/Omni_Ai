import pytest
from google.genai import types

from app.agents.tools import safe_eval
from app.evaluation import metrics
from app.services import llm_services


# ------------------------------------------------------------- calculator safety
def test_calculator_math():
    assert safe_eval("(12.5*8)/4 + sqrt(49)") == 32
    assert safe_eval("2**10") == 1024


@pytest.mark.parametrize("bad", ["__import__('os').system('dir')", "open('x')", "().__class__", "2**99999", "a+1"])
def test_calculator_rejects_dangerous_input(bad):
    with pytest.raises((ValueError, SyntaxError)):
        safe_eval(bad)


# ------------------------------------------------------------- agent loop with a scripted fake model
class _FakeResp:
    def __init__(self, parts, text=None):
        self.candidates = [type("C", (), {"content": types.Content(role="model", parts=parts)})()]
        self.text = text
        self.usage_metadata = None


def _call(name, args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


class _FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.aio = type("A", (), {"models": self})()

    async def generate_content(self, model, contents, config):
        return self.script.pop(0)


def _install(monkeypatch, script):
    fake = _FakeClient(script)  # ONE client shared by run + resume, so the script keeps its position
    monkeypatch.setattr(llm_services, "_client", lambda: (fake, "fake-model"))


def test_agent_tool_call_then_human_approval(client, alice, monkeypatch):
    script = [
        _FakeResp([_call("calculator", {"expression": "6*7"})]),
        _FakeResp([_call("send_email", {"to": "a@b.com", "subject": "hi", "body": "42"})]),
        _FakeResp([types.Part(text="Done. The answer is 42 and the email was queued.")], text="Done. The answer is 42 and the email was queued."),
    ]
    _install(monkeypatch, script)

    r = client.post("/api/v1/agent/run", headers=alice, json={"message": "6*7 then email it", "plan": False}).json()
    assert r["status"] == "awaiting_approval"  # paused BEFORE running the sensitive tool
    assert r["pending"]["tool"] == "send_email"
    assert any(s["type"] == "tool_result" and s["tool"] == "calculator" and "42" in s["result"] for s in r["steps"])

    done = client.post("/api/v1/agent/approve", headers=alice, json={"run_id": r["run_id"], "approve": True}).json()
    assert done["status"] == "done"
    assert "42" in done["answer"]
    assert any(s["type"] == "tool_result" and s["tool"] == "send_email" and s["ok"] for s in done["steps"])


def test_agent_rejection_is_respected(client, alice, monkeypatch):
    script = [
        _FakeResp([_call("save_note", {"title": "t", "content": "c"})]),
        _FakeResp([types.Part(text="Okay, I did not save it.")], text="Okay, I did not save it."),
    ]
    _install(monkeypatch, script)
    r = client.post("/api/v1/agent/run", headers=alice, json={"message": "save a note", "plan": False}).json()
    assert r["status"] == "awaiting_approval"
    done = client.post("/api/v1/agent/approve", headers=alice, json={"run_id": r["run_id"], "approve": False}).json()
    assert done["status"] == "done"
    assert any(s["type"] == "tool_result" and s["result"] == "Rejected by human" for s in done["steps"])


def test_agent_bad_tool_args_are_reported_to_model(client, alice, monkeypatch):
    script = [
        _FakeResp([_call("calculator", {"expression": "__import__('os')"})]),
        _FakeResp([types.Part(text="Sorry, I can't compute that.")], text="Sorry, I can't compute that."),
    ]
    _install(monkeypatch, script)
    r = client.post("/api/v1/agent/run", headers=alice, json={"message": "hack", "plan": False}).json()
    assert r["status"] == "done"
    assert any(s["type"] == "tool_result" and s["ok"] is False for s in r["steps"])


def test_other_user_cannot_approve(client, alice, bob, monkeypatch):
    script = [_FakeResp([_call("save_note", {"title": "t", "content": "c"})])]
    _install(monkeypatch, script)
    r = client.post("/api/v1/agent/run", headers=alice, json={"message": "note", "plan": False}).json()
    assert client.post("/api/v1/agent/approve", headers=bob, json={"run_id": r["run_id"], "approve": True}).status_code == 404


# ------------------------------------------------------------- evaluation metrics
def test_retrieval_metrics():
    item = {"relevant_keywords": ["30 days", "refund"]}
    hits = [{"text": "unrelated"}, {"text": "refund in 30 days"}, {"text": "other"}]
    m = metrics.score_retrieval(hits, item, k=3)
    assert m["hit"] == 1.0
    assert m["mrr"] == 0.5          # first relevant at rank 2
    assert m["precision"] == round(1 / 3, 3)
    assert m["recall"] == 1.0       # both keywords were found somewhere in the top-3


def test_metrics_no_relevant():
    m = metrics.score_retrieval([{"text": "x"}], {"relevant_keywords": ["zzz"]}, k=1)
    assert m == {"precision": 0.0, "recall": 0.0, "hit": 0.0, "mrr": 0.0}


def test_eval_retrieval_endpoint(client, alice):
    client.post("/api/v1/documents/upload", headers=alice, files=[("files", ("faq.txt", b"The warranty lasts 24 months from delivery. " * 5, "text/plain"))])
    import time

    for _ in range(50):
        docs = client.get("/api/v1/documents", headers=alice).json()
        if all(d["status"] != "processing" for d in docs):
            break
        time.sleep(0.2)
    body = {"dataset": [{"question": "how long is the warranty", "relevant_keywords": ["24 months"]}], "k": 3}
    r = client.post("/api/v1/eval/retrieval", headers=alice, json=body)
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"dense", "bm25", "hybrid"}
    assert r.json()["hybrid"]["aggregate"]["hit"] == 1.0


def test_monitor_summary(client, alice):
    s = client.get("/api/v1/monitor/summary", headers=alice)
    assert s.status_code == 200
    assert "totals" in s.json() and "by_kind" in s.json()
    assert client.get("/api/v1/monitor/system", headers=alice).json()["embedding"] == "fake:256"
