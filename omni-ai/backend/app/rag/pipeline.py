"""The RAG pipeline end to end.

INGEST  : file -> load (OCR if scanned) -> clean -> chunk -> embed -> store in Chroma (+ metadata)
ANSWER  : question -> retrieve (dense/bm25/hybrid) -> rerank -> relevance guard -> LLM with numbered
          context -> answer with [n] citations -> (optional) faithfulness check
"""
import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import get_settings
from app.database.db import SessionLocal
from app.models.document import Document
from app.rag import reranker, retriever
from app.rag.chunking import chunk_pages
from app.rag.cleaning import clean_pages
from app.rag.embeddings import get_embedder
from app.rag.loaders import load_file
from app.rag.retriever import Hit
from app.rag.vectorstore import get_vector_store
from app.schemas.chat import Usage
from app.services import llm_services

log = logging.getLogger("omniai.rag")

NOT_FOUND = "I couldn't find this in your documents."
RERANK_MIN = 3.0  # LLM relevance (0-10) below this = chunk is dropped

RAG_SYSTEM = (
    "You are OmniAI's document assistant.\n"
    "Rules:\n"
    "1. Answer ONLY from the numbered context passages. Never use outside knowledge.\n"
    "2. After every claim add the source number(s) like [1] or [2][3].\n"
    f"3. If the context does not contain the answer, reply exactly: {NOT_FOUND}\n"
    "4. Be concise and precise. Do not invent numbers, names or dates."
)


# ------------------------------------------------------------------ INGEST (sync, runs in background)
def ingest_document(
    doc_id: int, user_id: int, path: str, filename: str,
    strategy: str = "recursive", chunk_size: int = 800, overlap: int = 120, ocr: bool = True,
) -> None:
    def update(**fields):
        with SessionLocal() as db:
            doc = db.get(Document, doc_id)
            if doc:
                for k, v in fields.items():
                    setattr(doc, k, v)
                db.commit()

    try:
        loaded = load_file(path, ocr=ocr)
        pages = clean_pages(loaded.pages)
        chunks = chunk_pages(pages, strategy, chunk_size, overlap)
        if not chunks:
            update(status="failed", message="No readable text found. " + " ".join(loaded.warnings))
            return
        vectors = get_embedder().embed_documents([c.text for c in chunks])
        get_vector_store().add(
            ids=[f"d{doc_id}-c{c.index}" for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[
                {"doc_id": doc_id, "user_id": user_id, "filename": filename,
                 "page": c.page, "chunk_index": c.index, "strategy": strategy}
                for c in chunks
            ],
        )
        update(
            status="ready", n_pages=len(pages), n_chunks=len(chunks),
            ocr_pages=loaded.ocr_pages, message=" ".join(loaded.warnings)[:1000],
        )
        log.info("ingested doc=%s chunks=%d pages=%d", doc_id, len(chunks), len(pages))
    except Exception as exc:  # noqa: BLE001
        log.exception("ingest failed for doc %s", doc_id)
        update(status="failed", message=f"{type(exc).__name__}: {exc}"[:1000])


# ------------------------------------------------------------------ RETRIEVE
@dataclass
class Retrieval:
    hits: list[Hit]
    debug: dict = field(default_factory=dict)


async def retrieve(
    query: str, user_id: int, mode: str = "hybrid", k: int = 5,
    doc_ids: list[int] | None = None, use_rerank: bool = False,
) -> Retrieval:
    t0 = time.perf_counter()
    n_candidates = max(k * 3, 15) if use_rerank else max(k * 2, 10)
    hits = await asyncio.to_thread(retriever.search, query, user_id, mode, n_candidates, doc_ids)
    t1 = time.perf_counter()
    debug = {"mode": mode, "candidates": len(hits), "retrieve_ms": round((t1 - t0) * 1000), "reranked": False}

    if use_rerank and hits:
        hits = await reranker.rerank(query, hits, top_n=min(len(hits), 12))
        debug["reranked"] = any(h.rerank_score is not None for h in hits)
        debug["rerank_ms"] = round((time.perf_counter() - t1) * 1000)
        hits = [h for h in hits if h.rerank_score is None or h.rerank_score >= RERANK_MIN] if debug["reranked"] else hits
    else:
        # hallucination guard #1: drop chunks that are not actually similar to the question
        min_dense = get_settings().min_dense_score
        hits = [h for h in hits if (h.dense_score is None or h.dense_score >= min_dense)]
    debug["after_filter"] = len(hits)
    return Retrieval(hits[:k], debug)


# ------------------------------------------------------------------ ANSWER
@dataclass
class RagAnswer:
    answer: str
    found: bool
    hits: list[Hit]
    cited: set[int]
    usage: Usage
    debug: dict
    faithfulness: dict | None = None


def _format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {h.metadata.get('filename')}, page {h.metadata.get('page')})\n{h.text}"
        for i, h in enumerate(hits, start=1)
    )


async def answer_question(
    question: str, user_id: int, mode: str = "hybrid", k: int = 5,
    doc_ids: list[int] | None = None, use_rerank: bool = False, verify: bool = False,
    temperature: float = 0.1,
) -> RagAnswer:
    r = await retrieve(question, user_id, mode, k, doc_ids, use_rerank)
    empty = Usage(prompt_tokens=0, output_tokens=0, total_tokens=0)
    if not r.hits:  # hallucination guard #2: nothing relevant -> refuse WITHOUT calling the LLM
        return RagAnswer(NOT_FOUND, False, [], set(), empty, r.debug)

    prompt = f"Context:\n{_format_context(r.hits)}\n\nQuestion: {question}"
    result = await llm_services.generate_ai_response(
        prompt, None, RAG_SYSTEM, temperature=temperature, top_p=0.9, top_k=20
    )
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result.text) if 0 < int(n) <= len(r.hits)}
    found = NOT_FOUND.lower() not in result.text.lower()
    out = RagAnswer(result.text, found, r.hits, cited, result.usage, r.debug)

    if verify and found:
        from app.evaluation import judge

        try:
            out.faithfulness = await judge.faithfulness(result.text, [h.text for h in r.hits])
        except llm_services.LLMError as exc:
            out.faithfulness = {"error": str(exc)}
    return out


def sample_doc_path() -> Path:
    from app.core.config import PROJECT_ROOT

    return PROJECT_ROOT / "documents" / "samples" / "omniai_handbook.txt"
