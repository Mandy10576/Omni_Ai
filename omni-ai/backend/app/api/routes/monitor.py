from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.rate_limit import rate_limit
from app.database.db import get_db
from app.models.trace import Trace
from app.models.user import User
from app.rag.embeddings import get_embedder
from app.services.cache import get_cache

router = APIRouter(prefix="/monitor", tags=["monitoring"])


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[min(len(s) - 1, int(0.95 * len(s)))], 1)


@router.get("/summary")
def summary(scope: str = "me", user: User = Depends(rate_limit), db: Session = Depends(get_db)) -> dict:
    """Latency / tokens / cost per request type. Admins can pass ?scope=all."""
    q = select(Trace).order_by(Trace.id.desc()).limit(2000)
    if not (scope == "all" and user.role == "admin"):
        q = q.where(Trace.user_id == user.id)
    rows = list(db.scalars(q))

    by_kind: dict[str, list[Trace]] = defaultdict(list)
    for r in rows:
        by_kind[r.kind].append(r)

    kinds = {
        kind: {
            "requests": len(rs),
            "errors": sum(r.status != "ok" for r in rs),
            "avg_latency_ms": round(sum(r.latency_ms for r in rs) / len(rs), 1),
            "p95_latency_ms": _p95([r.latency_ms for r in rs]),
            "prompt_tokens": sum(r.prompt_tokens for r in rs),
            "output_tokens": sum(r.output_tokens for r in rs),
            "cost_usd": round(sum(r.cost_usd for r in rs), 6),
        }
        for kind, rs in by_kind.items()
    }
    return {
        "totals": {
            "requests": len(rows),
            "errors": sum(r.status != "ok" for r in rows),
            "tokens": sum(r.prompt_tokens + r.output_tokens for r in rows),
            "cost_usd": round(sum(r.cost_usd for r in rows), 6),
            "llm_calls": sum(r.llm_calls for r in rows),
        },
        "by_kind": kinds,
        "recent": [
            {
                "id": r.id, "time": r.created_at.isoformat(timespec="seconds"), "kind": r.kind, "status": r.status,
                "latency_ms": r.latency_ms, "tokens": r.prompt_tokens + r.output_tokens,
                "cost_usd": round(r.cost_usd, 6), "detail": r.detail[:120],
            }
            for r in rows[:40]
        ],
        "note": "Cost is an ESTIMATE from PRICE_INPUT_PER_1M / PRICE_OUTPUT_PER_1M in your .env.",
    }


@router.get("/system")
def system(user: User = Depends(rate_limit)) -> dict:
    s = get_settings()
    from app.rag.vectorstore import get_vector_store

    return {
        "llm_model": s.gemini_model,
        "embedding": get_embedder().name,
        "vector_chunks": get_vector_store().count(),
        "database": s.database_url.split(":", 1)[0],
        "cache": get_cache().backend,
        "rate_limit_per_minute": s.rate_limit_per_minute,
    }
