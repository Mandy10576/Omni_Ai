import uuid

import streamlit as st

import api
import theme

ICONS = {"plan": "🗺️", "tool_call": "🛠️", "tool_result": "📥", "approval_required": "✋", "final": "✅"}


def _step_html(s: dict) -> str:
    t = s["type"]
    if t == "plan":
        items = "".join(f"<li>{theme.esc(x)}</li>" for x in s.get("steps", [])) or "<li>(no plan)</li>"
        body = f"<b>Plan</b><ol style='margin:4px 0 0 18px'>{items}</ol>"
    elif t == "tool_call":
        body = f"Calling <code>{theme.esc(s['tool'])}</code> with <code>{theme.esc(s['args'])}</code>"
    elif t == "tool_result":
        kind = "ok" if s.get("ok") else "bad"
        body = f"{theme.badge('ok' if s.get('ok') else 'error', kind)} <code>{theme.esc(s['tool'])}</code> → {theme.esc(s.get('result', ''))}"
    elif t == "approval_required":
        body = f"Waiting for human approval to run <code>{theme.esc(s['tool'])}</code>"
    else:
        body = "Final answer"
    return f'<div class="step"><div class="ic">{ICONS.get(t, "•")}</div><div class="bd">{body}</div></div>'


def _show_run(run: dict, idx: int) -> None:
    st.markdown("".join(_step_html(s) for s in run["steps"]), unsafe_allow_html=True)
    if run["status"] == "awaiting_approval":
        p = run["pending"]
        st.markdown(
            f'<div class="approve"><b>✋ Human approval needed</b><br>The agent wants to run '
            f'<code>{theme.esc(p["tool"])}</code> with:<br><code>{theme.esc(p["args"])}</code></div>',
            unsafe_allow_html=True,
        )
        c1, c2, _ = st.columns([1, 1, 4])
        for col, label, ok in ((c1, "✅ Approve", True), (c2, "⛔ Reject", False)):
            if col.button(label, key=f"appr_{run['run_id']}_{ok}", type="primary" if ok else "secondary"):
                try:
                    with st.spinner("Resuming agent…"):
                        st.session_state.agent_log[idx]["run"] = api.post("/agent/approve", json={"run_id": run["run_id"], "approve": ok})
                    st.rerun()
                except api.ApiError as e:
                    st.error(e.detail)
    elif run["status"] == "error":
        st.error(run["error"])
    elif run["answer"]:
        st.markdown(run["answer"])


def render() -> None:
    st.session_state.setdefault("agent_log", [])
    st.session_state.setdefault("agent_session", uuid.uuid4().hex[:10])

    try:
        tools = api.get("/agent/tools")
    except api.ApiError as e:
        st.error(e.detail)
        return

    st.markdown(
        "".join(theme.badge(("✋ " if t["sensitive"] else "") + t["name"], "warn" if t["sensitive"] else "info") for t in tools),
        unsafe_allow_html=True,
    )
    st.caption("✋ = sensitive tool: the agent pauses until you approve. Try: *“What is 18% of 2450? Then email it to me@example.com”* "
               "or *“Search my documents for the refund window and save a note about it.”*")

    for i, entry in enumerate(st.session_state.agent_log):
        with st.chat_message("user"):
            st.write(entry["message"])
        with st.chat_message("assistant"):
            _show_run(entry["run"], i)

    c1, c2 = st.columns([5, 1])
    with st.form("agent_form", clear_on_submit=True):
        msg = st.text_input("Give the agent a task", placeholder="Search the web for … and calculate …")
        plan = st.checkbox("Plan first", value=True, help="Adds a planning LLM call before acting")
        go = st.form_submit_button("Run agent", type="primary")
    if go and msg.strip():
        try:
            with st.spinner("Agent is thinking and using tools…"):
                run = api.post("/agent/run", json={"message": msg, "session_id": st.session_state.agent_session, "plan": plan}, timeout=180)
            st.session_state.agent_log.append({"message": msg, "run": run})
            st.rerun()
        except api.ApiError as e:
            st.error(e.detail)

    if st.button("🧹 New conversation (clear agent memory)"):
        try:
            api.delete(f"/agent/memory/{st.session_state.agent_session}")
        except api.ApiError:
            pass
        st.session_state.agent_log = []
        st.session_state.agent_session = uuid.uuid4().hex[:10]
        st.rerun()
