import asyncio

from fastapi import APIRouter, Depends, HTTPException

from app.core.rate_limit import rate_limit
from app.core.tracing import trace_scope
from app.models.user import User
from app.rag import pipeline
from app.rag.retriever import Hit
from app.schemas.rag import AskRequest, AskResponse, SearchRequest, SearchResponse, SourceOut
from app.services import llm_services

router = APIRouter(prefix="/rag", tags=["rag"])


def to_source(n: int, h: Hit, cited: bool = False) -> SourceOut:
    m = h.metadata
    return SourceOut(
        n=n, doc_id=m.get("doc_id"), filename=m.get("filename"), page=m.get("page"), text=h.text,
        score=round(h.score, 4),
        dense_score=None if h.dense_score is None else round(h.dense_score, 4),
        bm25_score=None if h.bm25_score is None else round(h.bm25_score, 4),
        rerank_score=h.rerank_score, cited=cited,
    )


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, user: User = Depends(rate_limit)) -> SearchResponse:
    """Retrieval only (no LLM answer) - lets you inspect what the retriever finds."""
    async with trace_scope("rag_search", user.id, body.mode):
        r = await pipeline.retrieve(body.query, user.id, body.mode, body.k, body.doc_ids, body.rerank)
    return SearchResponse(hits=[to_source(i, h) for i, h in enumerate(r.hits, 1)], debug=r.debug)


@router.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, user: User = Depends(rate_limit)) -> AskResponse:
    async with trace_scope("rag_ask", user.id, body.mode):
        try:
            a = await pipeline.answer_question(
                body.query, user.id, body.mode, body.k, body.doc_ids, body.rerank, body.verify, body.temperature
            )
        except llm_services.LLMError as exc:
            raise HTTPException(502, str(exc))
        except RuntimeError as exc:  # e.g. embedding provider misconfigured
            raise HTTPException(502, str(exc))
    return AskResponse(
        answer=a.answer, found=a.found,
        sources=[to_source(i, h, i in a.cited) for i, h in enumerate(a.hits, 1)],
        usage=a.usage, debug=a.debug, faithfulness=a.faithfulness,
    )
