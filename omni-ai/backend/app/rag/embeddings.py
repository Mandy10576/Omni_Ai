"""Embeddings: text -> vector of numbers. Similar meaning => vectors point in similar directions.

Providers (EMBEDDING_PROVIDER in .env):
  gemini - Google's embedding API (light, no GPU needed)   [default]
  local  - sentence-transformers on your own machine/GPU    (pip install sentence-transformers)
  fake   - deterministic word-hash vectors, used only by tests
"""
import hashlib
import logging
import math
import re
import time
from functools import lru_cache

from app.core.config import get_settings
from app.services.cache import get_cache

log = logging.getLogger("omniai.embed")


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder:
    name = "base"
    dim = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder(Embedder):
    BATCH = 50

    def __init__(self) -> None:
        from google import genai

        s = get_settings()
        if not s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is missing in .env")
        self.client = genai.Client(api_key=s.gemini_api_key)
        self.model, self.dim = s.embedding_model, s.embedding_dim
        self.name = f"gemini:{self.model}:{self.dim}"

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        from google.genai import types

        cfg = types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim)
        for attempt in range(4):
            try:
                resp = self.client.models.embed_content(model=self.model, contents=texts, config=cfg)
                return [_normalize(list(e.values)) for e in resp.embeddings]
            except Exception as exc:  # noqa: BLE001
                transient = any(c in str(exc) for c in ("429", "503", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if attempt == 3 or not transient:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            out.extend(self._embed(texts[i : i + self.BATCH], "RETRIEVAL_DOCUMENT"))
        return out

    def embed_query(self, text: str) -> list[float]:
        key = "emb:" + hashlib.sha256(f"{self.name}|{text}".encode()).hexdigest()
        cache = get_cache()
        if (hit := cache.get(key)) is not None:  # Redis/memory cache: same question = no API call
            return hit
        vec = self._embed([text], "RETRIEVAL_QUERY")[0]
        cache.set(key, vec, ttl=3600)
        return vec


class LocalEmbedder(Embedder):
    def __init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("pip install sentence-transformers  (needs PyTorch)") from exc
        s = get_settings()
        self.model = SentenceTransformer(s.local_embedding_model)  # uses the GPU automatically if CUDA torch
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"local:{s.local_embedding_model}:{self.dim}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class FakeEmbedder(Embedder):
    """Hashing-trick bag-of-words: texts sharing words get similar vectors. Tests only."""

    dim = 256
    name = "fake:256"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            out.append(_normalize(v))
        return out


@lru_cache
def get_embedder() -> Embedder:
    provider = get_settings().embedding_provider
    if provider == "local":
        return LocalEmbedder()
    if provider == "fake":
        return FakeEmbedder()
    return GeminiEmbedder()
