"""Agent tools. A tool = name + description + parameter schema (what the LLM sees) + a Python function.
The LLM never runs code itself: it only *asks* for a tool call; our code decides whether and how to run it.
Tools marked sensitive=True are paused until a human approves them."""
import ast
import json
import math
import operator
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from app.core.config import get_settings
from app.services.cache import get_cache


@dataclass
class ToolContext:
    user_id: int


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # Gemini schema (uppercase types)
    func: Callable[[dict, ToolContext], Any]
    sensitive: bool = False


def _params(props: dict[str, tuple[str, str]], required: list[str]) -> dict:
    return {
        "type": "OBJECT",
        "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": required,
    }


# ---------------------------------------------------------------- calculator (SAFE: AST, never eval())
_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
}
_UN = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log,
    "log10": math.log10, "exp": math.exp, "abs": abs, "round": round, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("Expression too long")

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("Only numbers, + - * / ** % //, parentheses and basic math functions are allowed")

    return ev(ast.parse(expression, mode="eval").body)


def calculator(args: dict, ctx: ToolContext):
    value = safe_eval(str(args["expression"]))
    return {"expression": args["expression"], "value": value}


# ---------------------------------------------------------------- web search
def web_search(args: dict, ctx: ToolContext):
    from ddgs import DDGS

    n = max(1, min(int(args.get("max_results", 4)), 8))
    last: Exception | None = None
    for attempt in range(2):  # retry once on flaky network
        try:
            rows = DDGS().text(str(args["query"]), max_results=n)
            return [{"title": r.get("title"), "url": r.get("href"), "snippet": (r.get("body") or "")[:300]} for r in rows]
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1 + attempt)
    raise RuntimeError(f"Web search failed: {last}")


# ---------------------------------------------------------------- custom python tools
def get_datetime(args: dict, ctx: ToolContext):
    now = datetime.now(timezone.utc)
    return {"utc_iso": now.isoformat(timespec="seconds"), "weekday": now.strftime("%A")}


def word_stats(args: dict, ctx: ToolContext):
    text = str(args["text"])
    words = re.findall(r"\w+", text.lower())
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len([s for s in re.split(r"[.!?]+", text) if s.strip()]),
        "reading_time_seconds": round(len(words) / 200 * 60),
        "top_words": Counter(w for w in words if len(w) > 3).most_common(5),
    }


def search_documents(args: dict, ctx: ToolContext):
    from app.rag import retriever

    hits = retriever.search(str(args["query"]), ctx.user_id, mode="hybrid", n=4)
    if not hits:
        return "No relevant passages found in the user's documents."
    return [
        {"source": f"{h.metadata.get('filename')} p.{h.metadata.get('page')}", "text": h.text[:600]} for h in hits
    ]


def remember_fact(args: dict, ctx: ToolContext):
    cache = get_cache()
    key = f"agent:facts:{ctx.user_id}"
    facts = cache.get(key) or []
    facts.append(str(args["fact"])[:300])
    cache.set(key, facts[-20:], ttl=60 * 60 * 24 * 30)
    return "Saved to long-term memory."


# ---------------------------------------------------------------- SENSITIVE tools (need human approval)
def save_note(args: dict, ctx: ToolContext):
    d = get_settings().data_dir / "notes"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"user_{ctx.user_id}.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## {args['title']}\n{args['content']}\n")
    return f"Note '{args['title']}' saved."


def send_email(args: dict, ctx: ToolContext):
    """SIMULATED: writes to an outbox file. A real version would call SMTP / SES here."""
    d = get_settings().data_dir / "outbox"
    d.mkdir(parents=True, exist_ok=True)
    record = {"to": args["to"], "subject": args["subject"], "body": args["body"], "at": time.time()}
    with (d / f"user_{ctx.user_id}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return f"Email to {args['to']} queued (simulated)."


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("calculator", "Evaluate a math expression exactly. Always use this for arithmetic.",
             _params({"expression": ("STRING", "e.g. '(12.5*8)/3 + sqrt(49)'")}, ["expression"]), calculator),
        Tool("web_search", "Search the web for current information, news or facts you do not know.",
             _params({"query": ("STRING", "search query"), "max_results": ("INTEGER", "1-8, default 4")}, ["query"]),
             web_search),
        Tool("get_datetime", "Get the current UTC date and time.", {"type": "OBJECT", "properties": {}}, get_datetime),
        Tool("word_stats", "Count words, sentences, reading time and top words of a given text.",
             _params({"text": ("STRING", "text to analyse")}, ["text"]), word_stats),
        Tool("search_documents", "Search the user's uploaded documents (RAG) for relevant passages.",
             _params({"query": ("STRING", "what to look for")}, ["query"]), search_documents),
        Tool("remember_fact", "Store an important fact about the user/preferences in long-term memory.",
             _params({"fact": ("STRING", "short fact to remember")}, ["fact"]), remember_fact),
        Tool("save_note", "Save a note to the user's notebook file. Requires human approval.",
             _params({"title": ("STRING", "note title"), "content": ("STRING", "note body")}, ["title", "content"]),
             save_note, sensitive=True),
        Tool("send_email", "Send an email on the user's behalf (simulated). Requires human approval.",
             _params({"to": ("STRING", "recipient"), "subject": ("STRING", "subject"), "body": ("STRING", "body")},
                     ["to", "subject", "body"]), send_email, sensitive=True),
    ]
}
