import json

import streamlit as st

import api
import theme


def _token_stream(resp, state):
    """Generator for st.write_stream: yields text, stores usage/error in `state`."""
    resp.encoding = "utf-8"
    for line in resp.iter_lines(decode_unicode=True):
        if not line:
            continue
        ev = json.loads(line)
        if ev["type"] == "token":
            yield ev["text"]
        elif ev["type"] == "usage":
            state["usage"] = ev
        elif ev["type"] == "error":
            state["error"] = ev["detail"]


def render() -> None:
    chat_tab, struct_tab = st.tabs(["💬 Chat", "🧩 Structured output"])

    with chat_tab:
        st.session_state.setdefault("messages", [])
        st.session_state.setdefault("total_tokens", 0)

        with st.expander("⚙️ Model controls", expanded=False):
            c1, c2 = st.columns([2, 1])
            system_prompt = c1.text_area(
                "System prompt", "You are OmniAI, a helpful assistant. Keep answers clear and concise.", height=110
            )
            with c2:
                temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1, help="0 = focused/repeatable, 1+ = creative")
                top_p = st.slider("Top-P", 0.0, 1.0, 0.95, 0.05, help="Sample only from the smallest token set with this total probability")
                top_k = st.slider("Top-K", 1, 100, 40, help="Sample only from the K most likely tokens")

        theme.stats_row([
            ("Session tokens", st.session_state.total_tokens, "prompt + output"),
            ("Messages", len(st.session_state.messages), "kept in context (last 20 sent)"),
        ])
        if st.button("🧹 Clear chat"):
            st.session_state.messages, st.session_state.total_tokens = [], 0
            st.rerun()

        for m in st.session_state.messages:
            with st.chat_message("user" if m["role"] == "user" else "assistant"):
                st.write(m["content"])

        if prompt := st.chat_input("Ask OmniAI anything…"):
            with st.chat_message("user"):
                st.write(prompt)
            payload = {
                "message": prompt, "history": st.session_state.messages, "system_prompt": system_prompt,
                "temperature": temperature, "top_p": top_p, "top_k": top_k,
            }
            with st.chat_message("assistant"):
                state: dict = {}
                try:
                    resp = api.post("/chat/stream", json=payload, stream=True, timeout=120)
                    reply = st.write_stream(_token_stream(resp, state))
                    if "error" in state:
                        st.error(state["error"])
                    elif "usage" in state:
                        st.caption(f"{state['usage']['prompt_tokens']} in · {state['usage']['output_tokens']} out tokens")
                        st.session_state.messages += [
                            {"role": "user", "content": prompt}, {"role": "model", "content": reply},
                        ]
                        st.session_state.total_tokens += state["usage"]["total_tokens"]
                        st.rerun()
                except api.ApiError as e:
                    st.error(e.detail)

    with struct_tab:
        st.markdown("The model must return **valid JSON that matches a schema** – the foundation for agents, extraction and RAG pipelines.")
        try:
            presets = api.get("/structured/presets")
        except api.ApiError as e:
            st.error(e.detail)
            return
        titles = {p["key"]: p["title"] for p in presets}
        key = st.selectbox("Task", list(titles), format_func=lambda k: titles[k])
        preset = next(p for p in presets if p["key"] == key)
        text = st.text_area("Input text", preset["example"], height=110, key=f"struct_{key}")
        left, right = st.columns([1, 1])
        if left.button("▶ Run", type="primary"):
            try:
                with st.spinner("Generating JSON…"):
                    out = api.post("/structured/run", json={"preset": key, "text": text})
                right.markdown("**Validated result**")
                right.json(out["result"])
                right.caption(f"{out['usage']['total_tokens']} tokens")
            except api.ApiError as e:
                st.error(e.detail)
        with left.expander("Schema the model must follow"):
            st.json(preset["schema"])
