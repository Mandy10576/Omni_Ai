"""Retrieval: dense (embeddings), sparse (BM25), and hybrid (fused with Reciprocal Rank Fusion)."""
from dataclasses import dataclass, field

from app.rag.bm25 import BM25
from app.rag.embeddings import get_embedder
from app.rag.vectorstore import build_where, get_vector_store

MODES = ("dense", "bm25", "hybrid")
RRF_K = 60  # standard constant from the RRF paper


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float = 0.0
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    extra: dict = field(default_factory=dict)


def dense_search(query: str, user_id: int, n: int, doc_ids: list[int] | None) -> list[Hit]:
    vec = get_embedder().embed_query(query)
    rows = get_vector_store().query(vec, n, build_where(user_id, doc_ids))
    return [Hit(r["id"], r["text"], r["metadata"], score=r["score"], dense_score=r["score"]) for r in rows]


def bm25_search(query: str, user_id: int, n: int, doc_ids: list[int] | None) -> list[Hit]:
    rows = get_vector_store().get_all(build_where(user_id, doc_ids))
    if not rows:
        return []
    scores = BM25([r["text"] for r in rows]).scores(query)
    ranked = sorted(zip(rows, scores), key=lambda x: x[1], reverse=True)[:n]
    return [Hit(r["id"], r["text"], r["metadata"], score=s, bm25_score=s) for r, s in ranked if s > 0]


def hybrid_search(query: str, user_id: int, n: int, doc_ids: list[int] | None) -> list[Hit]:
    """RRF: score(doc) = sum 1/(60 + rank_in_each_list). Needs no score normalisation,
    because it only looks at RANKS (dense cosine and BM25 scores live on different scales)."""
    dense = dense_search(query, user_id, n, doc_ids)
    sparse = bm25_search(query, user_id, n, doc_ids)
    merged: dict[str, Hit] = {}
    for hits in (dense, sparse):
        for rank, h in enumerate(hits, start=1):
            m = merged.setdefault(h.id, Hit(h.id, h.text, h.metadata))
            m.score += 1.0 / (RRF_K + rank)
            m.dense_score = h.dense_score if h.dense_score is not None else m.dense_score
            m.bm25_score = h.bm25_score if h.bm25_score is not None else m.bm25_score
    return sorted(merged.values(), key=lambda h: h.score, reverse=True)[:n]


def search(query: str, user_id: int, mode: str = "hybrid", n: int = 20, doc_ids: list[int] | None = None) -> list[Hit]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    fn = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search}[mode]
    return fn(query, user_id, n, doc_ids)
