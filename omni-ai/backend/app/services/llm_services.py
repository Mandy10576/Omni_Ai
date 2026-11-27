import asyncio
import logging
from dataclasses import dataclass
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.core.config import get_settings
from app.core.tracing import add_usage
from app.schemas.chat import ChatMessage, Usage

log = logging.getLogger("omniai.llm")

MAX_HISTORY_MESSAGES = 20  # simple context-window control
T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Raised when the LLM call fails or config is wrong."""


@dataclass
class LLMResult:
    text: str
    usage: Usage


def trim_history(history: list[ChatMessage], limit: int = MAX_HISTORY_MESSAGES) -> list[ChatMessage]:
    """Keep only the most recent messages so the prompt never grows forever."""
    return history[-limit:]


def _client() -> tuple[genai.Client, str]:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMError("GEMINI_API_KEY is missing in .env")
    return genai.Client(api_key=settings.gemini_api_key), settings.gemini_model


def _usage(u) -> Usage:
    return Usage(
        prompt_tokens=(u.prompt_token_count or 0) if u else 0,
        output_tokens=((u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)) if u else 0,
        total_tokens=(u.total_token_count or 0) if u else 0,
    )


def _record(usage: Usage) -> Usage:
    add_usage(usage.prompt_tokens, usage.output_tokens)  # feeds the active trace_scope
    return usage


def _is_transient(exc: Exception) -> bool:
    msg = str(exc)
    return any(code in msg for code in ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))


async def _call_with_retry(fn, attempts: int = 4):
    """Retry transient API errors (rate limit / overload) with exponential backoff: 2s, 4s, 8s."""
    for i in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if i == attempts - 1 or not _is_transient(exc):
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    raise LLMError(
                        "Gemini rate limit / quota reached (free tier allows only a few requests per minute). "
                        "Wait about a minute and try again."
                    ) from exc
                raise LLMError(f"Gemini call failed: {exc}") from exc
            wait = 2 ** (i + 1)
            log.warning("transient LLM error (%s) - retry in %ss", str(exc)[:80], wait)
            await asyncio.sleep(wait)


def _prepare(user_message, history, system_prompt, temperature, top_p, top_k):
    client, model = _client()
    contents = [
        types.Content(role=m.role, parts=[types.Part(text=m.content)]) for m in trim_history(history or [])
    ]
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    config = types.GenerateContentConfig(
        system_instruction=system_prompt, temperature=temperature, top_p=top_p, top_k=top_k
    )
    return client, model, contents, config


async def generate_ai_response(
    user_message: str,
    history: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
) -> LLMResult:
    client, model, contents, config = _prepare(user_message, history, system_prompt, temperature, top_p, top_k)
    response = await _call_with_retry(
        lambda: client.aio.models.generate_content(model=model, contents=contents, config=config)
    )
    if not response.text:
        raise LLMError("Gemini returned an empty response")
    return LLMResult(text=response.text, usage=_record(_usage(response.usage_metadata)))


async def generate_text(
    prompt: str, system_prompt: str | None = None, temperature: float = 0.1
) -> LLMResult:
    """One-shot helper used by RAG answering, judges, rerankers."""
    return await generate_ai_response(prompt, None, system_prompt, temperature, 0.95, 40)


async def generate_structured(
    prompt: str,
    schema: type[T],
    system_prompt: str | None = None,
    temperature: float = 0.0,
    retries: int = 2,
) -> tuple[T, Usage]:
    """Ask the LLM for JSON that must match a Pydantic schema; validate and retry if it doesn't."""
    client, model = _client()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
    )
    total = Usage(prompt_tokens=0, output_tokens=0, total_tokens=0)
    last_err: Exception | None = None
    for _ in range(retries + 1):
        response = await _call_with_retry(
            lambda: client.aio.models.generate_content(model=model, contents=prompt, config=config)
        )
        u = _record(_usage(response.usage_metadata))
        total = Usage(
            prompt_tokens=total.prompt_tokens + u.prompt_tokens,
            output_tokens=total.output_tokens + u.output_tokens,
            total_tokens=total.total_tokens + u.total_tokens,
        )
        try:
            parsed = schema.model_validate_json(response.text or "")
            return parsed, total
        except ValidationError as exc:
            last_err = exc
            log.warning("structured output failed validation, retrying")
    raise LLMError(f"Model did not return valid JSON for {schema.__name__}: {last_err}")


async def stream_ai_response(
    user_message: str,
    history: list[ChatMessage] | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
):
    """Async generator: yields text chunks (str) and finally a Usage object."""
    client, model, contents, config = _prepare(user_message, history, system_prompt, temperature, top_p, top_k)
    last_usage = None
    try:
        stream = await client.aio.models.generate_content_stream(model=model, contents=contents, config=config)
        async for chunk in stream:
            if chunk.usage_metadata:
                last_usage = chunk.usage_metadata
            if chunk.text:
                yield chunk.text
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"Gemini stream failed: {exc}") from exc
    yield _record(_usage(last_usage))
