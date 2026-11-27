import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT.parent / ".env")  # fallback: .env one level up


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


class Settings:
    """Single place that reads environment variables (OOP: class = data + behaviour)."""

    def __init__(self) -> None:
        self.app_name = "OmniAI"

        # --- LLM ---
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

        # --- Embeddings: gemini | local (sentence-transformers) | fake (tests) ---
        self.embedding_provider = os.getenv("EMBEDDING_PROVIDER", "gemini")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
        self.embedding_dim = _int("EMBEDDING_DIM", 768)
        self.local_embedding_model = os.getenv(
            "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # --- Storage ---
        self.data_dir = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
        self.upload_dir = self.data_dir / "uploads"
        self.chroma_dir = self.data_dir / "chroma"
        self.log_dir = self.data_dir / "logs"
        self.database_url = os.getenv("DATABASE_URL", f"sqlite:///{(self.data_dir / 'omni.db').as_posix()}")
        self.redis_url = os.getenv("REDIS_URL") or None
        for d in (self.data_dir, self.upload_dir, self.chroma_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)

        # --- Security ---
        self.jwt_secret = os.getenv("JWT_SECRET") or ""
        self.jwt_expire_minutes = _int("JWT_EXPIRE_MINUTES", 60 * 12)
        self.rate_limit_per_minute = _int("RATE_LIMIT_PER_MINUTE", 60)
        self.max_upload_mb = _int("MAX_UPLOAD_MB", 15)
        self.cors_origins = [
            o.strip()
            for o in os.getenv(
                "CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
            ).split(",")
            if o.strip()
        ]

        # --- Cost estimation (USD per 1M tokens; ESTIMATES, set to your model's real price) ---
        self.price_input_per_m = _float("PRICE_INPUT_PER_1M", 0.10)
        self.price_output_per_m = _float("PRICE_OUTPUT_PER_1M", 0.40)

        # --- RAG defaults ---
        # cosine-similarity cut-off; the right value depends on the embedding model
        # (measured: Gemini embeddings give ~0.63-0.71 for relevant and ~0.51 for unrelated text)
        default_min = {"gemini": 0.55, "local": 0.30, "fake": 0.0}.get(self.embedding_provider, 0.5)
        self.min_dense_score = _float("MIN_DENSE_SCORE", default_min)


@lru_cache
def get_settings() -> Settings:
    # lru_cache => Settings sirf ek baar banti hai (singleton-like)
    return Settings()
