from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.chat import Usage

Mode = Literal["dense", "bm25", "hybrid"]


class DocumentOut(BaseModel):
    id: int
    filename: str
    status: str
    strategy: str
    n_pages: int
    n_chunks: int
    ocr_pages: int
    message: str
    created_at: datetime

    model_config = {"from_attributes": True}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: Mode = "hybrid"
    k: int = Field(default=5, ge=1, le=20)
    doc_ids: list[int] | None = None
    rerank: bool = False


class SourceOut(BaseModel):
    n: int
    doc_id: int | None
    filename: str | None
    page: int | None
    text: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    cited: bool = False


class SearchResponse(BaseModel):
    hits: list[SourceOut]
    debug: dict


class AskRequest(SearchRequest):
    verify: bool = False
    temperature: float = Field(default=0.1, ge=0, le=1)


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceOut]
    usage: Usage
    debug: dict
    faithfulness: dict | None = None


class ChunkPreviewRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)
    strategy: str = "recursive"
    chunk_size: int = Field(default=400, ge=100, le=4000)
    overlap: int = Field(default=60, ge=0, le=1000)
