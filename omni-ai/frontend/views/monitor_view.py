import pandas as pd
import streamlit as st

import api
import theme


def render() -> None:
    top, _ = st.columns([1, 5])
    top.button("🔄 Refresh")
    scope = "me"
    if st.session_state.get("user", {}).get("role") == "admin":
        scope = "all" if st.toggle("Admin: show all users", value=False) else "me"
    try:
        s = api.get("/monitor/summary", params={"scope": scope})
        sysinfo = api.get("/monitor/system")
    except api.ApiError as e:
        st.error(e.detail)
        return

    t = s["totals"]
    theme.stats_row([
        ("Requests", t["requests"], f"{t['errors']} errors"),
        ("LLM calls", t["llm_calls"], "incl. judges/rerank"),
        ("Tokens", f"{t['tokens']:,}", "prompt + output"),
        ("Est. cost", f"${t['cost_usd']:.4f}", "see PRICE_* in .env"),
    ])

    if s["by_kind"]:
        df = pd.DataFrame(s["by_kind"]).T
        st.markdown("##### Latency by request type")
        st.bar_chart(df[["avg_latency_ms", "p95_latency_ms"]])
        st.dataframe(df, width="stretch")
    else:
        st.info("No traffic yet. Use the other tabs and come back.")

    st.markdown("##### Recent requests (traces)")
    if s["recent"]:
        st.dataframe(pd.DataFrame(s["recent"]), width="stretch", hide_index=True)

    st.markdown("##### System")
    st.markdown("".join(theme.badge(f"{k}: {v}", "info") for k, v in sysinfo.items()), unsafe_allow_html=True)
    st.caption(s["note"])
