"""ChromaDB wrapper. Stores chunk text + vector + metadata (doc_id, user_id, filename, page...)."""
import re
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings
from app.rag.embeddings import get_embedder


def build_where(user_id: int, doc_ids: list[int] | None = None) -> dict:
    """Metadata filter. user_id is ALWAYS applied -> users can never see each other's chunks."""
    conds: list[dict] = [{"user_id": user_id}]
    if doc_ids:
        conds.append({"doc_id": {"$in": list(doc_ids)}})
    return conds[0] if len(conds) == 1 else {"$and": conds}


class VectorStore:
    def __init__(self) -> None:
        s = get_settings()
        self.client = chromadb.PersistentClient(
            path=str(s.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # one collection per embedding model: vectors from different models must never be mixed
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"omni_{get_embedder().name}")[:60]
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, ids, texts, embeddings, metadatas) -> None:
        for i in range(0, len(ids), 200):
            self.col.add(
                ids=ids[i : i + 200], documents=texts[i : i + 200],
                embeddings=embeddings[i : i + 200], metadatas=metadatas[i : i + 200],
            )

    def query(self, embedding: list[float], n: int, where: dict):
        total = self.col.count()
        if total == 0:
            return []
        res = self.col.query(
            query_embeddings=[embedding], n_results=min(n, total), where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"id": i, "text": d, "metadata": m, "score": 1.0 - dist}  # cosine distance -> similarity
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def get_all(self, where: dict):
        res = self.col.get(where=where, include=["documents", "metadatas"])
        return [{"id": i, "text": d, "metadata": m} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]

    def delete_document(self, user_id: int, doc_id: int) -> None:
        self.col.delete(where={"$and": [{"user_id": user_id}, {"doc_id": doc_id}]})

    def count(self) -> int:
        return self.col.count()


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()
