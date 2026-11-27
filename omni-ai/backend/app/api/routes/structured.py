from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.core.rate_limit import rate_limit
from app.core.tracing import trace_scope
from app.models.user import User
from app.schemas.chat import Usage
from app.services import llm_services
from app.services.structured import PRESETS

router = APIRouter(prefix="/structured", tags=["structured-output"])


class StructuredRequest(BaseModel):
    preset: str
    text: str = Field(..., min_length=1, max_length=6000)


class StructuredResponse(BaseModel):
    preset: str
    result: dict
    usage: Usage


@router.get("/presets")
def presets(user: User = Depends(rate_limit)) -> list[dict]:
    return [
        {"key": k, "title": v["title"], "example": v["example"], "schema": v["schema"].model_json_schema()}
        for k, v in PRESETS.items()
    ]


@router.post("/run", response_model=StructuredResponse)
async def run(body: StructuredRequest, user: User = Depends(rate_limit)) -> StructuredResponse:
    preset = PRESETS.get(body.preset)
    if not preset:
        raise HTTPException(404, f"Unknown preset. Choose from: {', '.join(PRESETS)}")
    async with trace_scope("structured", user.id, body.preset):
        try:
            parsed, usage = await llm_services.generate_structured(body.text, preset["schema"], preset["system"])
        except llm_services.LLMError as exc:
            raise HTTPException(502, str(exc))
    return StructuredResponse(preset=body.preset, result=parsed.model_dump(), usage=usage)
