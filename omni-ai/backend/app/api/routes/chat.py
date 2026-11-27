import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.rate_limit import rate_limit
from app.core.tracing import trace_scope
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse, Usage
from app.services import llm_services

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, user: User = Depends(rate_limit)) -> ChatResponse:
    async with trace_scope("chat", user.id):
        try:
            result = await llm_services.generate_ai_response(
                user_message=request.message,
                history=request.history,
                system_prompt=request.system_prompt,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
            )
        except llm_services.LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc))
    return ChatResponse(reply=result.text, model=get_settings().gemini_model, usage=result.usage)


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, user: User = Depends(rate_limit)) -> StreamingResponse:
    """NDJSON stream: one JSON event per line.
    {"type":"token","text":...} ... then {"type":"usage",...} (or {"type":"error",...})."""

    async def events():
        async with trace_scope("chat_stream", user.id):
            try:
                async for item in llm_services.stream_ai_response(
                    user_message=request.message,
                    history=request.history,
                    system_prompt=request.system_prompt,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    top_k=request.top_k,
                ):
                    if isinstance(item, Usage):
                        yield json.dumps({"type": "usage", **item.model_dump()}) + "\n"
                    else:
                        yield json.dumps({"type": "token", "text": item}) + "\n"
            except llm_services.LLMError as exc:
                # headers are already sent once streaming starts, so report errors as an event
                yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")
