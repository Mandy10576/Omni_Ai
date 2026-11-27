import json

import pandas as pd
import streamlit as st

import api
import theme

HELP = """**Dataset format** – one object per question:
- `question` (required)
- `relevant_keywords`: text a useful chunk must contain (used for precision / recall / MRR)
- `relevant_filenames`: files that should be retrieved
- `expected_answer`: reference answer (used for the *correctness* judge)"""


def _dataset_editor(key: str) -> list | None:
    if f"ds_{key}" not in st.session_state:
        try:
            st.session_state[f"ds_{key}"] = json.dumps(api.get("/eval/sample"), indent=2)
        except api.ApiError:
            st.session_state[f"ds_{key}"] = "[]"
    raw = st.text_area("Evaluation dataset (JSON)", key=f"ds_{key}", height=220)
    try:
        data = json.loads(raw)
        assert isinstance(data, list)
        return data
    except (ValueError, AssertionError):
        st.error("Dataset must be a valid JSON list.")
        return None


def _retrieval_tab() -> None:
    st.markdown("Does the retriever find the right chunks? Compare **dense vs BM25 vs hybrid** on your own questions. *(No LLM cost unless reranking.)*")
    with st.expander("Dataset help"):
        st.markdown(HELP)
    ds = _dataset_editor("retr")
    c1, c2 = st.columns(2)
    k = c1.slider("k (chunks retrieved)", 1, 10, 3, key="retr_k")
    rerank = c2.toggle("Include LLM rerank", value=False, key="retr_rr")
    if st.button("▶ Run retrieval evaluation", type="primary") and ds:
        try:
            with st.spinner("Evaluating…"):
                res = api.post("/eval/retrieval", json={"dataset": ds, "k": k, "rerank": rerank}, timeout=300)
            st.session_state["eval_retr"] = res
        except api.ApiError as e:
            st.error(e.detail)
    res = st.session_state.get("eval_retr")
    if res:
        agg = pd.DataFrame({m: v["aggregate"] for m, v in res.items()}).T
        st.markdown("##### Aggregate by retrieval mode")
        st.dataframe(agg, width="stretch")
        st.bar_chart(agg[["precision", "recall", "hit", "mrr"]])
        mode = st.selectbox("Per-question detail", list(res))
        st.dataframe(pd.DataFrame(res[mode]["per_question"]), width="stretch", hide_index=True)
        st.caption("Precision@k = noise level · Recall@k = coverage · Hit = found at least one · MRR = how high the first right chunk ranks.")


def _rag_tab() -> None:
    st.markdown("End-to-end quality of the **answers**, judged by an LLM (same ideas as RAGAS): *faithfulness*, *answer relevance*, *correctness*.")
    st.warning("Each question costs several LLM calls (answer + 2–3 judges). Free-tier API keys have low per-minute limits, so keep the dataset small.", icon="⚠️")
    ds = _dataset_editor("rag")
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Retrieval", ["hybrid", "dense", "bm25"], key="rag_mode")
    k = c2.slider("k", 1, 10, 3, key="rag_k")
    rerank = c3.toggle("Rerank", value=False, key="rag_rr")
    if st.button("▶ Run RAG evaluation", type="primary") and ds:
        try:
            with st.spinner("Answering and judging each question… this can take a minute"):
                res = api.post("/eval/rag", json={"dataset": ds, "mode": mode, "k": k, "rerank": rerank}, timeout=900)
            st.session_state["eval_rag"] = res
        except api.ApiError as e:
            st.error(e.detail)
    res = st.session_state.get("eval_rag")
    if res:
        a = res["aggregate"]
        fmt = lambda x: "–" if x is None else f"{x:.2f}"  # noqa: E731
        theme.stats_row([
            ("Faithfulness", fmt(a["faithfulness"]), "claims backed by sources"),
            ("Answer relevance", fmt(a["answer_relevance"]), "0-1"),
            ("Correctness", fmt(a["correctness"]), "vs expected answer"),
            ("Hallucinating Qs", a["questions_with_hallucination"], f"of {a['total']} questions"),
        ])
        if a.get("errors"):
            st.error(f"{a['errors']} question(s) failed: {a.get('first_error')}")
        cost = res.get("cost", {})
        st.caption(f"{cost.get('llm_calls', 0)} LLM calls · {cost.get('prompt_tokens', 0)}+{cost.get('output_tokens', 0)} tokens · ≈ ${cost.get('estimated_usd', 0)}")
        rows = res["per_question"]
        st.dataframe(pd.DataFrame([{k_: v for k_, v in r.items() if k_ not in ("hallucinated_claims", "sources")} for r in rows]), width="stretch", hide_index=True)
        for r in rows:
            if r.get("hallucinated_claims"):
                with st.expander(f"⚠️ Unsupported claims – {r['question']}"):
                    for c in r["hallucinated_claims"]:
                        st.markdown(f"- {c}")


def render() -> None:
    retr, rag = st.tabs(["🎯 Retrieval quality", "🧪 Answer quality (RAG)"])
    with retr:
        _retrieval_tab()
    with rag:
        _rag_tab()
