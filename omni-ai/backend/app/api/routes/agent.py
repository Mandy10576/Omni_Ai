from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.agents import agent as agent_mod
from app.agents.tools import TOOLS
from app.core.rate_limit import rate_limit
from app.core.tracing import trace_scope
from app.models.user import User

router = APIRouter(prefix="/agent", tags=["agent"])


class RunRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    plan: bool = True


class ApproveRequest(BaseModel):
    run_id: str
    approve: bool


class RunOut(BaseModel):
    run_id: str
    status: str
    answer: str | None
    error: str | None
    pending: dict | None
    steps: list[dict]


def _out(run: agent_mod.Run) -> RunOut:
    return RunOut(run_id=run.id, status=run.status, answer=run.answer, error=run.error, pending=run.pending, steps=run.steps)


@router.get("/tools")
def tools(user: User = Depends(rate_limit)) -> list[dict]:
    return [{"name": t.name, "description": t.description, "sensitive": t.sensitive} for t in TOOLS.values()]


@router.post("/run", response_model=RunOut)
async def run(body: RunRequest, user: User = Depends(rate_limit)) -> RunOut:
    async with trace_scope("agent", user.id):
        r = await agent_mod.start_run(user.id, body.message, body.session_id, body.plan)
    return _out(r)


@router.post("/approve", response_model=RunOut)
async def approve(body: ApproveRequest, user: User = Depends(rate_limit)) -> RunOut:
    r = agent_mod.get_run(body.run_id, user.id)
    if not r:
        raise HTTPException(404, "Run not found")
    if r.status != "awaiting_approval":
        raise HTTPException(409, f"Run is not waiting for approval (status={r.status})")
    async with trace_scope("agent_resume", user.id):
        r = await agent_mod.resume_run(r, body.approve)
    return _out(r)


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, user: User = Depends(rate_limit)) -> RunOut:
    r = agent_mod.get_run(run_id, user.id)
    if not r:
        raise HTTPException(404, "Run not found")
    return _out(r)


@router.delete("/memory/{session_id}", status_code=204)
def clear_memory(session_id: str, user: User = Depends(rate_limit)) -> None:
    agent_mod.clear_memory(user.id, session_id)
