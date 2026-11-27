import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))  # so `import api, theme, views` works from any cwd

import api  # noqa: E402
import theme  # noqa: E402
from views import agent_view, chat_view, knowledge_view, lab_view, monitor_view  # noqa: E402

st.set_page_config(page_title="OmniAI", page_icon="🌀", layout="wide")
theme.inject()


def login_screen() -> None:
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        theme.hero("Chat · Documents · Agents · Evaluation")
        st.markdown("&nbsp;", unsafe_allow_html=True)
        login_tab, reg_tab = st.tabs(["Log in", "Create account"])
        with login_tab, st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary", width="stretch"):
                try:
                    data = api.login(u, p)
                    st.session_state.token, st.session_state.user = data["access_token"], data["user"]
                    st.rerun()
                except api.ApiError as e:
                    st.error(e.detail)
        with reg_tab, st.form("register"):
            u = st.text_input("Choose a username", help="3-32 letters, digits, . _ -")
            p = st.text_input("Choose a password (min 8 chars)", type="password")
            if st.form_submit_button("Create account", type="primary", width="stretch"):
                try:
                    api.register(u, p)
                    data = api.login(u, p)
                    st.session_state.token, st.session_state.user = data["access_token"], data["user"]
                    st.rerun()
                except api.ApiError as e:
                    st.error(e.detail)
        st.caption("The first account created becomes the admin.")


def main_app() -> None:
    user = st.session_state.user
    with st.sidebar:
        theme.hero("v1.0")
        st.markdown(f"**{theme.esc(user['username'])}** {theme.badge(user['role'], 'info')}", unsafe_allow_html=True)
        if st.button("Log out", width="stretch"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.divider()
        st.caption("Modules")
        st.markdown("💬 Chat & structured output\n\n📚 Document intelligence (RAG)\n\n🛠️ Agent with tools\n\n📊 Evaluation lab\n\n🛰️ Monitoring")

    theme.hero()
    try:
        info = api.get("/monitor/system")
        theme.strip([("model", info["llm_model"]), ("embeddings", info["embedding"]),
                     ("chunks", str(info["vector_chunks"])), ("db", info["database"]), ("cache", info["cache"])])
    except api.ApiError as e:
        if e.status == 401:
            st.rerun()
        st.error(e.detail)
        return

    chat, kb, agent, lab, mon = st.tabs(["💬 Chat", "📚 Knowledge", "🛠️ Agent", "📊 Eval Lab", "🛰️ Monitor"])
    with chat:
        chat_view.render()
    with kb:
        knowledge_view.render()
    with agent:
        agent_view.render()
    with lab:
        lab_view.render()
    with mon:
        monitor_view.render()


if st.session_state.get("token") and st.session_state.get("user"):
    main_app()
else:
    login_screen()
