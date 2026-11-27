import pandas as pd
import streamlit as st

import api
import theme


def _status_badge(status: str) -> str:
    return theme.badge(status, {"ready": "ok", "processing": "warn", "failed": "bad"}.get(status, "mut"))


@st.fragment(run_every=5)
def _library_list() -> None:
    """Auto-refreshes every 5s so you can watch background ingestion finish."""
    try:
        docs = api.get("/documents")
    except api.ApiError as e:
        st.error(e.detail)
        return
    if not docs:
        st.info("No documents yet. Upload a file or load the sample handbook.")
        return
    for d in docs:
        c1, c2 = st.columns([6, 1])
        extra = f" · OCR on {d['ocr_pages']} page(s)" if d["ocr_pages"] else ""
        c1.markdown(
            f'<div class="card"><b>{theme.esc(d["filename"])}</b> {_status_badge(d["status"])}'
            f'{theme.badge(d["strategy"], "mut")}<br>'
            f'<span style="color:var(--muted);font-size:.82rem">{d["n_pages"]} pages · {d["n_chunks"]} chunks{extra}</span>'
            + (f'<br><span style="color:var(--amber);font-size:.8rem">{theme.esc(d["message"])}</span>' if d["message"] else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        if c2.button("🗑", key=f"del_{d['id']}", help="Delete document and its vectors"):
            try:
                api.delete(f"/documents/{d['id']}")
                st.rerun()
            except api.ApiError as e:
                st.error(e.detail)


def _library_tab() -> None:
    strategies = api.get("/documents/strategies")
    with st.expander("⬆️ Upload documents", expanded=True):
        files = st.file_uploader(
            "PDF, DOCX, TXT, MD, PNG, JPG (scanned files use OCR)",
            type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg"], accept_multiple_files=True,
        )
        c1, c2, c3 = st.columns(3)
        strategy = c1.selectbox("Chunking strategy", list(strategies), format_func=lambda k: k, help="\n".join(f"{k}: {v}" for k, v in strategies.items()))
        size = c2.slider("Chunk size (chars)", 200, 2000, 800, 50)
        overlap = c3.slider("Overlap (chars)", 0, 400, 120, 10)
        ocr = st.checkbox("Use OCR for scanned pages / images", value=True)
        b1, b2 = st.columns([1, 1])
        if b1.button("Upload & index", type="primary", disabled=not files):
            try:
                api.post(
                    "/documents/upload",
                    files=[("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files],
                    data={"strategy": strategy, "chunk_size": size, "overlap": overlap, "ocr": str(ocr).lower()},
                )
                st.success("Uploaded. Indexing runs in the background – watch the status below.")
            except api.ApiError as e:
                st.error(e.detail)
        if b2.button("✨ Load sample handbook"):
            try:
                api.post("/documents/load-sample")
                st.success("Sample loaded.")
            except api.ApiError as e:
                st.error(e.detail)
    st.markdown("#### Your library")
    _library_list()


def _doc_filter() -> list[int] | None:
    try:
        docs = [d for d in api.get("/documents") if d["status"] == "ready"]
    except api.ApiError:
        return None
    chosen = st.multiselect("Limit to documents (metadata filter)", [d["id"] for d in docs],
                            format_func=lambda i: next(d["filename"] for d in docs if d["id"] == i))
    return chosen or None


def _ask_tab() -> None:
    doc_ids = _doc_filter()
    c1, c2, c3, c4 = st.columns(4)
    mode = c1.selectbox("Retrieval", ["hybrid", "dense", "bm25"], help="hybrid = BM25 + embeddings fused with RRF")
    k = c2.slider("Top-k chunks", 1, 10, 4)
    rerank = c3.toggle("Rerank (LLM)", value=True, help="Second-pass scoring; drops irrelevant chunks")
    verify = c4.toggle("Verify faithfulness", value=False, help="Extra LLM call that fact-checks the answer against the sources")

    with st.form("ask_form", clear_on_submit=False):
        q = st.text_input("Ask your documents", placeholder="e.g. What is the refund policy?")
        go = st.form_submit_button("Ask", type="primary")
    if go and q.strip():
        try:
            with st.spinner("Retrieving → reranking → answering…"):
                res = api.post("/rag/ask", json={"query": q, "mode": mode, "k": k, "rerank": rerank, "verify": verify, "doc_ids": doc_ids}, timeout=150)
            st.session_state["last_ask"] = res
        except api.ApiError as e:
            st.error(e.detail)

    res = st.session_state.get("last_ask")
    if res:
        if not res["found"]:
            st.markdown(theme.badge("not found in your documents", "warn"), unsafe_allow_html=True)
        st.markdown(res["answer"])
        f = res.get("faithfulness")
        if f and "score" in f:
            st.markdown(theme.score_badge(f["score"], "faithfulness") + (
                theme.badge(f"{len(f['hallucinated_claims'])} unsupported claim(s)", "bad") if f["hallucinated_claims"] else theme.badge("no hallucination detected", "ok")),
                unsafe_allow_html=True)
            if f["hallucinated_claims"]:
                st.warning("Unsupported: " + " | ".join(f["hallucinated_claims"]))
        if res["sources"]:
            st.markdown("##### Sources")
            st.markdown("".join(theme.source_card(s) for s in res["sources"]), unsafe_allow_html=True)
        with st.expander("🔬 Retrieval debug"):
            st.json({**res["debug"], "tokens": res["usage"]})


def _search_tab() -> None:
    st.caption("Retrieval only – no LLM. Compare how dense, BM25 and hybrid rank the same query.")
    with st.form("search_form"):
        q = st.text_input("Query", placeholder="e.g. 1,299 rupees")
        k = st.slider("Top-k", 1, 10, 4)
        go = st.form_submit_button("Search all modes", type="primary")
    if go and q.strip():
        cols = st.columns(3)
        for col, mode in zip(cols, ["dense", "bm25", "hybrid"]):
            with col:
                st.markdown(f"**{mode}**")
                try:
                    r = api.post("/rag/search", json={"query": q, "mode": mode, "k": k})
                    st.caption(f"{r['debug']['retrieve_ms']} ms · {len(r['hits'])} hits")
                    st.markdown("".join(theme.source_card(h) for h in r["hits"]) or "_no hits_", unsafe_allow_html=True)
                except api.ApiError as e:
                    st.error(e.detail)


def _chunk_lab_tab() -> None:
    st.caption("See exactly how each chunking strategy splits the same text.")
    sample = ("Refunds are allowed within 30 days of purchase. After that, you may cancel but not refund. "
              "Support is open Monday to Saturday.\n\nSecurity: files are encrypted with AES-256. Backups run every 6 hours.\n\n"
              "Mobile apps exist for Android and iOS. Offline mode needs a Business plan.")
    text = st.text_area("Text", sample, height=140)
    c1, c2 = st.columns(2)
    size = c1.slider("Chunk size", 100, 600, 180, 10, key="lab_size")
    overlap = c2.slider("Overlap", 0, 200, 30, 5, key="lab_overlap")
    strategies = ["fixed", "recursive", "sentence", "paragraph"]
    cols = st.columns(len(strategies))
    for col, s in zip(cols, strategies):
        with col:
            try:
                r = api.post("/documents/chunk-preview", json={"text": text, "strategy": s, "chunk_size": size, "overlap": overlap})
                st.markdown(f"**{s}** — {r['n_chunks']} chunks, avg {r['avg_chars']}")
                for i, c in enumerate(r["chunks"], 1):
                    st.markdown(f'<div class="src"><div class="h">chunk {i} · {len(c)} chars</div><div class="t">{theme.esc(c)}</div></div>', unsafe_allow_html=True)
            except api.ApiError as e:
                st.error(e.detail)


def render() -> None:
    lib, ask, search, lab = st.tabs(["📚 Library", "🔎 Ask documents", "🧭 Search lab", "✂️ Chunk lab"])
    with lib:
        _library_tab()
    with ask:
        _ask_tab()
    with search:
        _search_tab()
    with lab:
        _chunk_lab_tab()
