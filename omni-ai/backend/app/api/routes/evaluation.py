import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.config import PROJECT_ROOT
from app.core.rate_limit import rate_limit
from app.core.tracing import estimate_cost, trace_scope
from app.evaluation import runner
from app.models.user import User
from app.rag.retriever import MODES
from app.schemas.rag import Mode
from app.services import llm_services

router = APIRouter(prefix="/eval", tags=["evaluation"])


class DatasetItem(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    expected_answer: str | None = None
    relevant_keywords: list[str] = []
    relevant_filenames: list[str] = []


class RetrievalEvalRequest(BaseModel):
    dataset: list[DatasetItem]
    modes: list[Mode] = list(MODES)
    k: int = Field(default=5, ge=1, le=15)
    rerank: bool = False
    doc_ids: list[int] | None = None


class RagEvalRequest(BaseModel):
    dataset: list[DatasetItem]
    mode: Mode = "hybrid"
    k: int = Field(default=5, ge=1, le=15)
    rerank: bool = False
    doc_ids: list[int] | None = None


@router.get("/sample")
def sample_dataset(user: User = Depends(rate_limit)) -> list[dict]:
    path = PROJECT_ROOT / "evaluation" / "sample_dataset.json"
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/retrieval")
async def eval_retrieval(body: RetrievalEvalRequest, user: User = Depends(rate_limit)) -> dict:
    try:
        async with trace_scope("eval_retrieval", user.id):
            return await runner.eval_retrieval(
                [d.model_dump() for d in body.dataset], user.id, body.modes, body.k, body.rerank, body.doc_ids
            )
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except (llm_services.LLMError, RuntimeError) as exc:
        raise HTTPException(502, str(exc))


@router.post("/rag")
async def eval_rag(body: RagEvalRequest, user: User = Depends(rate_limit)) -> dict:
    try:
        async with trace_scope("eval_rag", user.id) as scope:
            out = await runner.eval_rag(
                [d.model_dump() for d in body.dataset], user.id, body.mode, body.k, body.rerank, body.doc_ids
            )
            out["cost"] = {
                "prompt_tokens": scope.acc["prompt"], "output_tokens": scope.acc["output"],
                "llm_calls": scope.acc["calls"],
                "estimated_usd": round(estimate_cost(scope.acc["prompt"], scope.acc["output"]), 6),
            }
            return out
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except (llm_services.LLMError, RuntimeError) as exc:
        raise HTTPException(502, str(exc))
