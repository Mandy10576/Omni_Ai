import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import agent, auth, chat, documents, evaluation, monitor, rag, structured
from app.api.routes.health import router as health_router
from app.core.config import get_settings
from app.core.logging_setup import setup_logging
from app.database.db import init_db

setup_logging()
log = logging.getLogger("omniai.http")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # create tables if they do not exist
    log.info("OmniAI started | model=%s | embeddings=%s", get_settings().gemini_model, get_settings().embedding_provider)
    yield


app = FastAPI(
    title="OmniAI",
    description="Intelligent Knowledge Assistant: chat, RAG, agents, evaluation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,  # only our own frontend, never "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    """Request id + timing + access log + basic security headers on every response."""
    rid = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Response-Time-ms"] = f"{ms:.0f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    log.info("%s %s -> %s %.0fms [%s]", request.method, request.url.path, response.status_code, ms, rid)
    return response


API = "/api/v1"
app.include_router(health_router, prefix=API)
for r in (auth.router, chat.router, structured.router, documents.router, rag.router, agent.router, evaluation.router, monitor.router):
    app.include_router(r, prefix=API)


@app.get("/")
def root():
    return {"application": "OmniAI", "message": "Welcome to OmniAI", "status": "running", "docs": "/docs"}
