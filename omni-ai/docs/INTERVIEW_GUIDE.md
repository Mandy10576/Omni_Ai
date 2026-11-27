# OmniAI – Interview Guide

## 30-second pitch
"OmniAI is a full-stack AI assistant I built to learn production AI engineering. It has a streaming chatbot with structured outputs, a RAG pipeline with OCR, hybrid BM25 + dense retrieval, reranking and cited answers, a tool-calling agent with human approval, an evaluation lab that measures retrieval and answer quality, and a FastAPI backend with JWT auth, PostgreSQL, Redis, tracing and Docker. I wrote the core algorithms (BM25, RRF, chunkers, agent loop, judges) from scratch so I understand what frameworks hide."

## Resume bullets (fill in YOUR measured numbers before using)
- Built a multi-tenant **RAG** system (FastAPI, ChromaDB, Gemini): OCR for scanned PDFs, four chunking strategies, **hybrid BM25 + dense retrieval fused with Reciprocal Rank Fusion**, LLM reranking and citation-grounded answers; refuses without an LLM call when nothing relevant is retrieved.
- Implemented a **tool-calling agent** (planner, multi-step loop, short/long-term memory, retries) with a **human-approval gate** for sensitive actions and an AST-based safe calculator.
- Created an **evaluation lab**: Precision@k / Recall@k / MRR plus LLM-judged faithfulness, relevance and correctness on custom datasets; used it to compare dense vs BM25 vs hybrid *(your result: ____)*.
- Productionised with **JWT auth + roles, rate limiting, background ingestion, request tracing (latency / tokens / cost), PostgreSQL, Redis and Docker Compose**; 39 automated tests.

## Questions you should be able to answer

**Tokens & parameters** – *What is temperature? Top-K vs Top-P?*
Temperature rescales the next-token probability distribution: low = focused, high = diverse. Top-K keeps the K most likely tokens; Top-P keeps the smallest set whose probabilities sum to P. I use low temperature for RAG and JSON, higher for creative chat. Even at 0 outputs aren't perfectly identical (GPU floating-point, server batching).

**Context window** – *What happens when the conversation gets long?*
The model is stateless; I resend history each call. Cost and latency grow and the window can overflow, so I trim to the most recent messages (token-based summarisation is the next step).

**Streaming** – *Why NDJSON and how do you handle errors?*
Tokens are flushed as they're generated, cutting perceived latency. Because the 200 status is sent before the body, mid-stream failures are sent as an `error` event.

**Chunking** – *How do you pick chunk size?*
Too small loses context, too large dilutes the embedding and wastes tokens. Start ~500–800 chars with ~15% overlap, use recursive splitting, then **measure** with retrieval metrics instead of guessing. The Chunk Lab shows the differences.

**Hybrid search** – *Why BM25 + embeddings?*
Embeddings capture meaning but can miss exact tokens (IDs, numbers, names); BM25 does the opposite. RRF combines ranks (`Σ 1/(60+rank)`) so no score calibration is needed.

**Reranking** – *Why a second stage?*
First-stage retrieval is cheap but coarse. Re-scoring only the top ~12 candidates with a stronger model (here an LLM acting as cross-encoder) improves precision; it also gives a threshold to drop irrelevant chunks.

**Hallucination** – *How do you reduce it?*
Scope retrieval, similarity cut-off, rerank filter, "answer only from context and cite" prompt at low temperature, refuse when no evidence (without calling the LLM), and optional claim-level faithfulness verification.

**Evaluation** – *How do you know it works?*
Separate retrieval metrics (precision, recall, hit, MRR) from generation metrics (faithfulness, relevance, correctness) so I can tell which stage fails. LLM-as-judge is noisy and biased, so I keep datasets small and inspectable and check judge outputs by hand. RAGAS implements the same ideas.

**Agents** – *Function calling vs agent?*
Function calling = the model emits a structured request to call a tool. An agent is the loop around it: run the tool, feed the result back, repeat until done, with limits, memory and safeguards. Sensitive tools need approval; tool errors go back to the model so it can recover.

**Security** – *What did you do?*
Salted PBKDF2 hashes, JWT with expiry, role checks, per-user data isolation by metadata filter, rate limiting, upload validation and random filenames, no `eval`, CORS allow-list, secrets only in env vars.

**Scaling** – *What would you change for 10× traffic?*
Move agent run state and BM25 to Redis/persistent index, swap Chroma for Qdrant/pgvector, run workers (Celery/RQ) for ingestion, add caching of embeddings/answers, and put the API behind a load balancer with autoscaling.

**From scratch vs framework**
From scratch = full control and understanding, more code to maintain. LangChain/LlamaIndex = faster integration and ecosystem, but abstractions can hide cost and bugs. I built it raw first so I can adopt a framework deliberately.
