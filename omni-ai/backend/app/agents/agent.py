"""The agent loop (ReAct style), written by hand:

    think -> model asks for tool(s) -> we run them -> feed results back -> think again ... -> final answer

- Planning        : optional first LLM call that writes a short step plan.
- Multi-step      : loop repeats until the model answers without a tool call (or MAX_STEPS).
- Memory          : short-term = recent turns of the session; long-term = facts saved by `remember_fact`.
- Error handling  : tool errors are returned TO the model so it can recover; LLM errors stop the run cleanly.
- Human approval  : sensitive tools pause the run ('awaiting_approval') until /agent/approve is called.
"""
import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from google.genai import types
from pydantic import BaseModel

from app.agents.tools import TOOLS, ToolContext
from app.services import llm_services
from app.services.cache import get_cache

log = logging.getLogger("omniai.agent")
MAX_STEPS = 6
MAX_RUNS = 200


class Plan(BaseModel):
    steps: list[str]


@dataclass
class Run:
    id: str
    user_id: int
    session_id: str
    user_message: str
    status: str = "running"  # running | awaiting_approval | done | error
    contents: list = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    queue: list = field(default_factory=list)       # function calls still to execute
    responses: list = field(default_factory=list)   # function responses for the current turn
    pending: dict | None = None
    decision: bool | None = None
    answer: str | None = None
    error: str | None = None
    system: str = ""
    loops: int = 0


RUNS: "OrderedDict[str, Run]" = OrderedDict()  # in-process; use Redis if you run several workers


def get_run(run_id: str, user_id: int) -> Run | None:
    run = RUNS.get(run_id)
    return run if run and run.user_id == user_id else None


def _tool_config(system: str) -> types.GenerateContentConfig:
    decls = [types.FunctionDeclaration(name=t.name, description=t.description, parameters=t.parameters) for t in TOOLS.values()]
    return types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.2,
        tools=[types.Tool(function_declarations=decls)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # WE run the loop
    )


def _history_key(user_id: int, session_id: str) -> str:
    return f"agent:hist:{user_id}:{session_id}"


def _build_system(user_id: int) -> str:
    facts = get_cache().get(f"agent:facts:{user_id}") or []
    facts_txt = ("\nKnown facts about the user (long-term memory):\n- " + "\n- ".join(facts)) if facts else ""
    return (
        "You are OmniAI Agent. Solve the user's task step by step, using tools whenever they help. "
        "Use calculator for ANY arithmetic. Use search_documents for questions about the user's files. "
        "Use web_search for current events. Never invent tool results. "
        "Sensitive actions (save_note, send_email) need human approval - just call the tool; the system asks the human. "
        "When you have enough information, reply to the user clearly and concisely.\n"
        f"Current UTC time: {datetime.now(timezone.utc).isoformat(timespec='seconds')}{facts_txt}"
    )


async def start_run(user_id: int, message: str, session_id: str, plan: bool) -> Run:
    run = Run(id=uuid.uuid4().hex[:12], user_id=user_id, session_id=session_id, user_message=message)
    run.system = _build_system(user_id)

    # short-term memory: replay the last turns of this session
    for turn in get_cache().get(_history_key(user_id, session_id)) or []:
        run.contents.append(types.Content(role=turn["role"], parts=[types.Part(text=turn["text"])]))
    run.contents.append(types.Content(role="user", parts=[types.Part(text=message)]))

    RUNS[run.id] = run
    while len(RUNS) > MAX_RUNS:
        RUNS.popitem(last=False)

    if plan:
        try:
            p, _ = await llm_services.generate_structured(
                f"Task: {message}\nAvailable tools: {', '.join(TOOLS)}\n"
                "Write a short numbered plan (2-5 steps) to solve the task. Mention which tool each step needs, if any.",
                Plan, "You are a planning module for an AI agent.",
            )
            run.steps.append({"type": "plan", "steps": p.steps})
            run.system += "\nFollow this plan unless results say otherwise:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(p.steps))
        except llm_services.LLMError as exc:
            run.steps.append({"type": "plan", "steps": [], "error": str(exc)})

    await _drive(run)
    return run


async def resume_run(run: Run, approve: bool) -> Run:
    if run.status != "awaiting_approval":
        return run
    run.decision = approve
    run.status = "running"
    await _drive(run)
    return run


async def _execute(tool, args: dict, ctx: ToolContext) -> dict:
    t0 = time.perf_counter()
    for attempt in range(2):  # one retry for flaky tools
        try:
            result = await asyncio.to_thread(tool.func, args, ctx)
            return {"ok": True, "result": result, "ms": round((time.perf_counter() - t0) * 1000)}
        except (KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            # bad arguments from the model: retrying will not help, tell the model what went wrong
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "ms": 0}
        except Exception as exc:  # noqa: BLE001
            if attempt == 1:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "ms": round((time.perf_counter() - t0) * 1000)}
            await asyncio.sleep(1)
    return {"ok": False, "error": "unknown"}


def _short(value: Any, limit: int = 600) -> str:
    s = value if isinstance(value, str) else str(value)
    return s if len(s) <= limit else s[:limit] + "..."


async def _process_queue(run: Run) -> bool:
    """Run queued tool calls. Returns True if the run paused for human approval."""
    ctx = ToolContext(user_id=run.user_id)
    while run.queue:
        call = run.queue[0]
        tool = TOOLS.get(call.name)
        args = dict(call.args or {})
        if tool is None:
            outcome = {"ok": False, "error": f"Unknown tool '{call.name}'"}
        else:
            if tool.sensitive:
                if run.decision is None:
                    run.status = "awaiting_approval"
                    run.pending = {"tool": call.name, "args": args}
                    run.steps.append({"type": "approval_required", "tool": call.name, "args": args})
                    return True
                approved, run.decision, run.pending = run.decision, None, None
                if not approved:
                    run.steps.append({"type": "tool_result", "tool": call.name, "ok": False, "result": "Rejected by human"})
                    run.responses.append(types.Part.from_function_response(
                        name=call.name, response={"error": "The user REJECTED this action. Do not retry it; tell the user."}))
                    run.queue.pop(0)
                    continue
            run.steps.append({"type": "tool_call", "tool": call.name, "args": args})
            outcome = await _execute(tool, args, ctx)
        run.steps.append({
            "type": "tool_result", "tool": call.name, "ok": outcome["ok"], "ms": outcome.get("ms", 0),
            "result": _short(outcome.get("result", outcome.get("error"))),
        })
        payload = {"result": outcome["result"]} if outcome["ok"] else {"error": outcome["error"]}
        run.responses.append(types.Part.from_function_response(name=call.name, response=payload))
        run.queue.pop(0)
    return False


async def _drive(run: Run) -> None:
    client, model = llm_services._client()
    config = _tool_config(run.system)
    try:
        while run.loops < MAX_STEPS:
            if run.queue:
                if await _process_queue(run):
                    return  # paused for approval
                run.contents.append(types.Content(role="user", parts=run.responses))
                run.responses = []

            response = await llm_services._call_with_retry(
                lambda: client.aio.models.generate_content(model=model, contents=run.contents, config=config)
            )
            llm_services._record(llm_services._usage(response.usage_metadata))
            candidate = response.candidates[0].content if response.candidates else None
            parts = (candidate.parts or []) if candidate else []
            calls = [p.function_call for p in parts if p.function_call]
            run.loops += 1

            if not calls:
                run.answer = response.text or "(no answer)"
                run.status = "done"
                run.steps.append({"type": "final"})
                _save_memory(run)
                return
            run.contents.append(candidate)  # keep the model's turn exactly as returned (incl. signatures)
            run.queue = list(calls)
        run.answer = "I reached the step limit before finishing. Try a simpler or more specific request."
        run.status = "done"
        run.steps.append({"type": "final", "note": "max_steps"})
    except llm_services.LLMError as exc:
        run.status, run.error = "error", str(exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("agent crashed")
        run.status, run.error = "error", f"{type(exc).__name__}: {exc}"


def _save_memory(run: Run) -> None:
    cache = get_cache()
    key = _history_key(run.user_id, run.session_id)
    hist = cache.get(key) or []
    hist += [{"role": "user", "text": run.user_message}, {"role": "model", "text": run.answer or ""}]
    cache.set(key, hist[-12:], ttl=60 * 60 * 24)


def clear_memory(user_id: int, session_id: str) -> None:
    get_cache().delete(_history_key(user_id, session_id))
