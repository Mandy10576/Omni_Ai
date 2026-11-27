"""Reranking: first-stage retrieval is fast but rough; a second pass re-scores the top candidates
more carefully (here: the LLM acts as a cross-encoder). Slower, so only run it on ~10-20 hits."""
import logging

from pydantic import BaseModel, Field

from app.rag.retriever import Hit
from app.services import llm_services

log = logging.getLogger("omniai.rerank")


class _Score(BaseModel):
    index: int
    score: float = Field(ge=0, le=10)


class _RerankResult(BaseModel):
    scores: list[_Score]


async def rerank(query: str, hits: list[Hit], top_n: int = 8) -> list[Hit]:
    if not hits:
        return hits
    cand = hits[:top_n]
    passages = "\n\n".join(f"[{i}] {h.text[:700]}" for i, h in enumerate(cand))
    prompt = (
        f"Question: {query}\n\nPassages:\n{passages}\n\n"
        "Rate how useful each passage is for answering the question, 0 (irrelevant) to 10 (directly answers). "
        "Return a score for every passage index."
    )
    try:
        result, _ = await llm_services.generate_structured(
            prompt, _RerankResult, system_prompt="You are a strict relevance judge for a search engine."
        )
    except llm_services.LLMError as exc:
        log.warning("rerank failed, keeping original order: %s", exc)
        return hits
    by_idx = {s.index: s.score for s in result.scores}
    for i, h in enumerate(cand):
        h.rerank_score = by_idx.get(i, 0.0)
    cand.sort(key=lambda h: h.rerank_score or 0.0, reverse=True)
    return cand + hits[top_n:]
