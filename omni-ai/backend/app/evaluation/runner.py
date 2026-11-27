import asyncio
import time

from app.evaluation import judge, metrics
from app.rag import pipeline
from app.services import llm_services

MAX_QUESTIONS = 15


def _check(items: list[dict]) -> list[dict]:
    if not items:
        raise ValueError("Dataset is empty")
    if len(items) > MAX_QUESTIONS:
        raise ValueError(f"Max {MAX_QUESTIONS} questions per run")
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not it.get("question"):
            raise ValueError(f"Item {i + 1} needs a 'question'")
    return items


async def eval_retrieval(items: list[dict], user_id: int, modes: list[str], k: int, rerank: bool, doc_ids=None) -> dict:
    """Run the same questions through each retrieval mode so you can COMPARE dense vs bm25 vs hybrid."""
    items = _check(items)
    result: dict = {}
    for mode in modes:
        rows = []
        for it in items:
            t0 = time.perf_counter()
            r = await pipeline.retrieve(it["question"], user_id, mode, k, doc_ids, rerank)
            latency = (time.perf_counter() - t0) * 1000
            hits = [{"text": h.text, "filename": h.metadata.get("filename")} for h in r.hits]
            row = {"question": it["question"], "latency_ms": round(latency), "n_hits": len(hits)}
            row.update(metrics.score_retrieval(hits, it, k))
            rows.append(row)
        result[mode] = {"aggregate": metrics.aggregate(rows), "per_question": rows}
    return result


async def eval_rag(items: list[dict], user_id: int, mode: str, k: int, rerank: bool, doc_ids=None) -> dict:
    """End-to-end: answer each question, then judge faithfulness / relevance / correctness."""
    items = _check(items)
    sem = asyncio.Semaphore(2)  # be gentle with the API rate limit

    async def one(it: dict) -> dict:
        async with sem:
            t0 = time.perf_counter()
            try:
                a = await pipeline.answer_question(it["question"], user_id, mode, k, doc_ids, rerank)
                latency = (time.perf_counter() - t0) * 1000
                row = {
                    "question": it["question"], "answer": a.answer, "found": a.found,
                    "latency_ms": round(latency), "tokens": a.usage.total_tokens,
                    "sources": [h.metadata.get("filename") for h in a.hits],
                }
                hits = [{"text": h.text, "filename": h.metadata.get("filename")} for h in a.hits]
                row.update({f"retrieval_{k_}": v for k_, v in metrics.score_retrieval(hits, it, k).items()})
                if a.found:
                    f, rel = await asyncio.gather(
                        judge.faithfulness(a.answer, [h.text for h in a.hits]),
                        judge.answer_relevance(it["question"], a.answer),
                    )
                    row["faithfulness"] = f["score"]
                    row["hallucinated_claims"] = f["hallucinated_claims"]
                    row["answer_relevance"] = rel["normalized"]
                    if it.get("expected_answer"):
                        c = await judge.correctness(it["question"], a.answer, it["expected_answer"])
                        row["correctness"] = c["normalized"]
                else:
                    row["faithfulness"] = None
                    row["answer_relevance"] = None
                return row
            except llm_services.LLMError as exc:
                return {"question": it["question"], "error": str(exc)}

    rows = await asyncio.gather(*[one(it) for it in items])
    ok = [r for r in rows if "error" not in r]

    def avg(key: str):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "aggregate": {
            "faithfulness": avg("faithfulness"),
            "answer_relevance": avg("answer_relevance"),
            "correctness": avg("correctness"),
            "retrieval_precision": avg("retrieval_precision"),
            "retrieval_recall": avg("retrieval_recall"),
            "avg_latency_ms": avg("latency_ms"),
            "answered": sum(r.get("found", False) for r in ok),
            "total": len(rows),
            "questions_with_hallucination": sum(bool(r.get("hallucinated_claims")) for r in ok),
            "errors": len(rows) - len(ok),
            "first_error": next((r["error"] for r in rows if "error" in r), None),
        },
        "per_question": rows,
    }
