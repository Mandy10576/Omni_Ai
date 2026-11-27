"""Lightweight tracing: wrap a request in trace_scope(...); every LLM call inside adds its
token usage to the scope; on exit one Trace row (latency, tokens, cost) is stored."""
import logging
import time
from contextvars import ContextVar

from app.core.config import get_settings

log = logging.getLogger("omniai.trace")
_current: ContextVar[dict | None] = ContextVar("omni_trace", default=None)


def add_usage(prompt_tokens: int, output_tokens: int) -> None:
    acc = _current.get()
    if acc is not None:
        acc["prompt"] += prompt_tokens
        acc["output"] += output_tokens
        acc["calls"] += 1


def estimate_cost(prompt_tokens: int, output_tokens: int) -> float:
    s = get_settings()
    return prompt_tokens / 1e6 * s.price_input_per_m + output_tokens / 1e6 * s.price_output_per_m


class trace_scope:
    def __init__(self, kind: str, user_id: int | None = None, detail: str = "") -> None:
        self.kind, self.user_id, self.detail = kind, user_id, detail
        self.status = "ok"

    def __enter__(self):
        self.t0 = time.perf_counter()
        self.acc = {"prompt": 0, "output": 0, "calls": 0}
        _current.set(self.acc)
        return self

    def __exit__(self, exc_type, exc, tb):
        _current.set(None)
        if exc_type is not None:
            self.status = "error"
            self.detail = (self.detail + " | " + str(exc))[:500]
        self._save()
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb):
        return self.__exit__(exc_type, exc, tb)

    def _save(self) -> None:
        from app.database.db import SessionLocal
        from app.models.trace import Trace

        latency = (time.perf_counter() - self.t0) * 1000
        cost = estimate_cost(self.acc["prompt"], self.acc["output"])
        try:
            with SessionLocal() as db:
                db.add(
                    Trace(
                        user_id=self.user_id, kind=self.kind, status=self.status,
                        latency_ms=round(latency, 1), llm_calls=self.acc["calls"],
                        prompt_tokens=self.acc["prompt"], output_tokens=self.acc["output"],
                        cost_usd=cost, detail=self.detail[:1000],
                    )
                )
                db.commit()
        except Exception:  # noqa: BLE001 - tracing must never break a request
            log.exception("failed to store trace")
        log.info(
            "trace kind=%s status=%s latency=%.0fms tokens=%d/%d",
            self.kind, self.status, latency, self.acc["prompt"], self.acc["output"],
        )
