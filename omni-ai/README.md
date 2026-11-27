# 🌀 OmniAI – Intelligent Knowledge Assistant

A full-stack AI engineering portfolio project: **chat, document Q&A (RAG), a tool-using agent, an evaluation lab and production-style monitoring**, built mostly from scratch in Python so every moving part is understandable.

| Module | What it does |
|---|---|
| 💬 **Chat** | Streaming LLM chat, system prompts, temperature / Top-K / Top-P, history trimming, token tracking, **structured JSON output** (Pydantic-validated) |
| 📚 **Document intelligence (RAG)** | PDF / DOCX / TXT / image upload → OCR for scans → cleaning → 4 chunking strategies → embeddings → ChromaDB → **hybrid search (BM25 + dense, RRF)** → LLM **reranking** → answers with **[n] citations** and hallucination guards |
| 🛠️ **Agent** | Hand-written ReAct loop with function calling: calculator (AST-safe), web search, document search, custom Python tools, planning, short/long-term memory, retries, **human approval for sensitive tools** |
| 📊 **Evaluation** | Precision@k, Recall@k, Hit@k, MRR, **faithfulness / answer relevance / correctness** (LLM-as-judge, RAGAS-style), hallucination detection, custom datasets |
| 🛰️ **Production** | FastAPI, JWT auth + roles, SQLAlchemy (SQLite → PostgreSQL), Redis cache + rate limiting, background ingestion, tracing (latency / tokens / est. cost), logging, Docker Compose |

## Architecture

```mermaid
flowchart LR
  UI[Streamlit UI<br/>Aurora theme] -->|JWT + REST / NDJSON stream| API

  subgraph API[FastAPI backend]
    direction TB
    MW[Middleware: CORS · request-id · security headers · logging]
    R[Routes: auth · chat · structured · documents · rag · agent · eval · monitor]
    SVC[Services: LLM wrapper retry/structured/stream · cache · tracing]
    RAG[RAG: loaders+OCR → clean → chunk → embed → retrieve → rerank → answer]
    AG[Agent: planner + tool loop + approval gate]
    EV[Evaluation: metrics + LLM judges]
    MW --> R --> SVC
    R --> RAG
    R --> AG
    R --> EV
  end

  SVC --> LLM[(Gemini API)]
  RAG --> EMB[(Embeddings)]
  RAG --> CH[(ChromaDB<br/>vectors + metadata)]
  API --> DB[(SQL: users · documents · traces)]
  API --> RD[(Redis / memory<br/>cache · rate limit · agent memory)]
  AG --> TOOLS[Tools: calculator · web search · doc search · notes · email]
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Interview prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) · Deploy: [docs/DEPLOY_AWS.md](docs/DEPLOY_AWS.md)

## Quick start (Windows PowerShell)

```powershell
cd omni-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then put your GEMINI_API_KEY and a random JWT_SECRET inside

# terminal 1 – backend (Swagger docs at http://127.0.0.1:8001/docs)
cd backend
uvicorn app.main:app --reload --port 8001

# terminal 2 – frontend (http://localhost:8501)
cd omni-ai
streamlit run frontend/app.py
```

Create an account in the UI (the first account becomes **admin**), open **Knowledge → Load sample handbook**, then ask *"What is the refund policy?"*.

Port 8000 free? Use `--port 8000` and set `$env:OMNI_API_URL="http://127.0.0.1:8000"` before starting Streamlit.

### Tests

```powershell
pytest tests            # 39 tests, no API key needed (fake embeddings + scripted fake LLM)
```

### Docker (PostgreSQL + Redis + backend + frontend)

```powershell
# add POSTGRES_PASSWORD=<something strong> to .env first
docker compose up --build       # UI: http://localhost:8501   API docs: http://localhost:8000/docs
```

## Project structure

```
omni-ai/
├─ backend/app/
│  ├─ api/routes/      auth · chat · structured · documents · rag · agent · evaluation · monitor · health
│  ├─ core/            config · security (JWT, PBKDF2) · rate_limit · tracing · logging
│  ├─ services/        llm_services (retry, streaming, structured) · cache · structured presets
│  ├─ rag/             loaders · ocr · cleaning · chunking · embeddings · vectorstore · bm25 · retriever · reranker · pipeline
│  ├─ agents/          tools · agent (planner, loop, memory, approval)
│  ├─ evaluation/      metrics · judge · runner
│  ├─ database/ models/ schemas/
│  └─ main.py
├─ frontend/           app.py · theme.py · api.py · views/ (chat, knowledge, agent, lab, monitor)
├─ tests/  documents/samples/  evaluation/sample_dataset.json  docker/  learning/
└─ docker-compose.yml  requirements.txt  .env.example
```

## Key design decisions

- **Raw Python first, frameworks later.** BM25, RRF, chunkers, the agent loop and the judges are hand-written so you know what LangChain/LlamaIndex/RAGAS hide. Swapping them in later is a small, well-understood change.
- **Hybrid retrieval.** Dense search finds meaning, BM25 finds exact terms (numbers, names, IDs). RRF fuses *ranks*, so no score normalisation is needed.
- **Hallucination defence in depth:** metadata-scoped retrieval → similarity cut-off → LLM rerank filter → strict "answer only from context + cite [n]" prompt at low temperature → "not found" refusal *without calling the LLM* → optional faithfulness verification.
- **Multi-tenant by construction:** every chunk carries `user_id`; every query is filtered by it (tested).
- **Honest evaluation:** retrieval metrics and answer quality are measured separately, so you can tell *which stage* is failing.
- **Human in the loop:** sensitive agent tools pause until approved; rejections are fed back to the model.

## Security notes

Secrets only in `.env` (git-ignored) · salted PBKDF2 password hashes · JWT auth + admin role · per-user rate limits and login throttling · upload type/size limits, random on-disk filenames (no path traversal) · calculator uses an AST allow-list, never `eval` · CORS limited to the UI origin · security headers · non-root Docker user.

## Known limitations (good talking points)

- Agent run state and BM25 indexes live in process memory → use Redis / a persistent index for multi-worker deployments.
- Chroma is single-node; switch to Qdrant/pgvector when scaling.
- Cost figures are *estimates* from `PRICE_*` env vars; free-tier Gemini keys have low per-minute quotas (the app retries with backoff and shows a clear message).
- The "send email" tool is simulated; the cloud deployment steps are documented but not executed here.
