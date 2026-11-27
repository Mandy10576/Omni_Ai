# Architecture

## Request flow: "What is the refund policy?"

```mermaid
sequenceDiagram
  participant U as UI
  participant A as FastAPI /rag/ask
  participant R as Retriever
  participant C as ChromaDB
  participant L as LLM
  U->>A: POST question + JWT
  A->>A: auth · rate limit · open trace_scope
  A->>R: search(mode=hybrid, user_id filter)
  R->>C: dense query (embedding of question)
  R->>R: BM25 over the user's chunks
  R->>R: fuse ranks with RRF
  A->>L: rerank top candidates (0-10 relevance)
  A->>A: drop low-relevance chunks (guard)
  alt nothing relevant
    A-->>U: "I couldn't find this" (0 tokens)
  else
    A->>L: strict prompt + numbered context
    L-->>A: answer with [n] citations
    A-->>U: answer + sources + debug + usage
  end
  A->>A: close trace_scope -> save latency/tokens/cost
```

## Ingestion flow

`upload (202 Accepted)` → file saved under a random name → **background task**: load (pypdf / python-docx / text; OCR via RapidOCR for pages with almost no text) → clean (unicode, hyphenation, headers/footers, page numbers) → chunk per page (keeps page numbers for citations) → batch embed → write vectors + metadata `{doc_id, user_id, filename, page, chunk_index, strategy}` → update document status (`processing → ready | failed`). The UI polls the list.

## Agent loop

```mermaid
flowchart TD
  A[User task] --> P[Optional plan LLM call]
  P --> M[LLM with tool declarations]
  M -->|text only| F[Final answer + save memory]
  M -->|function call| Q{tool sensitive?}
  Q -- no --> X[Run tool, retry once on failure]
  Q -- yes --> W[Pause: awaiting_approval]
  W -->|approve| X
  W -->|reject| N[Tell model: user rejected]
  X --> B[Send tool result back]
  N --> B
  B --> M
```

Guards: max 6 loops, tool errors returned to the model (it can recover), LLM errors end the run cleanly, runs are owned by a user (others get 404).

## Data model

| Table | Purpose |
|---|---|
| `users` | username, PBKDF2 hash, role (`admin` for the first account) |
| `documents` | per-user files, status, chunk/page/OCR counts, warnings |
| `traces` | one row per request: kind, latency, LLM calls, tokens, estimated cost, status |

Vectors and chunk text live in ChromaDB (collection name includes the embedding model, so vectors from different models are never mixed).

## Why these choices

| Choice | Reason |
|---|---|
| Gemini embeddings by default | No 2 GB PyTorch download; switch to local `sentence-transformers` with one env var |
| ChromaDB | Zero-ops, persistent, supports metadata filters; Qdrant/pgvector are the scale-up path |
| LLM reranker | Works without a cross-encoder download; slower but simple to explain |
| SQLite → PostgreSQL via `DATABASE_URL` | Same SQLAlchemy code; Docker uses Postgres |
| Redis with in-memory fallback | App runs anywhere; Redis gives shared state across workers |
| NDJSON streaming events | Lets the server send tokens, then usage, and report mid-stream errors after headers are sent |
