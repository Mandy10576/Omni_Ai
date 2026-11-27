import time

from app.rag import bm25, chunking
from app.rag.cleaning import clean_text
from app.rag.loaders import Page
from app.schemas.chat import Usage
from app.services import llm_services

LONG = (
    "Refunds are allowed within 30 days of purchase. " * 12
    + "\n\nSupport is open Monday to Saturday. " * 12
    + "\n\nData is encrypted with AES-256 at rest. " * 12
)


def test_every_strategy_respects_size():
    for strat in chunking.STRATEGIES:
        chunks = chunking.chunk_text(LONG, strat, size=300, overlap=50)
        assert chunks, strat
        assert all(len(c) <= 330 for c in chunks), (strat, max(map(len, chunks)))


def test_overlap_makes_chunks_share_text():
    chunks = chunking.chunk_text("word " * 400, "fixed", size=100, overlap=30)
    assert len(chunks) > 2
    assert chunks[0][-10:].strip() in chunks[1]


def test_chunks_keep_page_numbers():
    pages = [Page(1, "alpha " * 100), Page(2, "beta " * 100)]
    chunks = chunking.chunk_pages(pages, "recursive", 200, 20)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_unknown_strategy():
    import pytest

    with pytest.raises(ValueError):
        chunking.chunk_text("x", "magic")


def test_cleaning():
    assert clean_text("exam-\nple   text") == "example text"
    assert clean_text("hello\n\n\n\n\nworld") == "hello\n\nworld"
    assert "12" not in clean_text("some text\n12\nmore text").split()


def test_bm25_prefers_exact_keyword():
    docs = ["the cat sat on the mat", "refund policy is 30 days", "encryption uses AES-256"]
    scores = bm25.BM25(docs).scores("refund days")
    assert scores.index(max(scores)) == 1


def _wait_ready(client, headers, n=1, timeout=20):
    for _ in range(timeout * 5):
        docs = client.get("/api/v1/documents", headers=headers).json()
        if docs and all(d["status"] != "processing" for d in docs):
            return docs
        time.sleep(0.2)
    raise AssertionError("ingestion did not finish")


def test_upload_search_ask_isolation_delete(client, alice, bob, monkeypatch):
    r = client.post(
        "/api/v1/documents/upload",
        headers=alice,
        files=[("files", ("policy.txt", LONG.encode(), "text/plain"))],
        data={"strategy": "recursive", "chunk_size": "300", "overlap": "40"},
    )
    assert r.status_code == 202, r.text
    docs = _wait_ready(client, alice)
    assert docs[0]["status"] == "ready" and docs[0]["n_chunks"] > 1

    for mode in ("dense", "bm25", "hybrid"):
        s = client.post("/api/v1/rag/search", headers=alice, json={"query": "refund within 30 days", "mode": mode, "k": 3})
        assert s.status_code == 200, s.text
        hits = s.json()["hits"]
        assert hits and "30 days" in hits[0]["text"], mode
        assert hits[0]["filename"] == "policy.txt"

    # LLM replaced by a fake; check citations + sources flow through
    async def fake(prompt, history=None, system_prompt=None, **kw):
        assert "Context:" in prompt and "[1]" in prompt
        return llm_services.LLMResult("Refunds within 30 days [1].", Usage(prompt_tokens=5, output_tokens=5, total_tokens=10))

    monkeypatch.setattr(llm_services, "generate_ai_response", fake)
    a = client.post("/api/v1/rag/ask", headers=alice, json={"query": "refund within 30 days", "mode": "hybrid"}).json()
    assert a["found"] and a["sources"][0]["cited"] is True

    # another user must not see alice's chunks (metadata filter on user_id)
    other = client.post("/api/v1/rag/search", headers=bob, json={"query": "refund within 30 days"}).json()
    assert other["hits"] == []
    ask_other = client.post("/api/v1/rag/ask", headers=bob, json={"query": "refund within 30 days"}).json()
    assert ask_other["found"] is False  # refused without calling the LLM

    # bob cannot delete alice's doc; alice can
    doc_id = docs[0]["id"]
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=alice).status_code == 204
    gone = client.post("/api/v1/rag/search", headers=alice, json={"query": "refund"}).json()
    assert all(h["filename"] != "policy.txt" for h in gone["hits"])  # its vectors are really deleted


def test_upload_rejects_bad_type_and_traversal(client, alice):
    r = client.post("/api/v1/documents/upload", headers=alice, files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415
    r = client.post("/api/v1/documents/upload", headers=alice, files=[("files", ("../../x.txt", b"hello world text here", "text/plain"))])
    assert r.status_code == 202
    assert ".." not in client.get("/api/v1/documents", headers=alice).json()[0]["filename"]


def test_chunk_preview(client, alice):
    r = client.post("/api/v1/documents/chunk-preview", headers=alice, json={"text": LONG, "strategy": "sentence", "chunk_size": 200, "overlap": 30})
    assert r.status_code == 200 and r.json()["n_chunks"] > 1
