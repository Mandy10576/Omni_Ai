"""OmniAI 'Aurora' theme: dark glass cards, violet->cyan gradients, mono labels."""
import html

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#070b14; --surface:rgba(255,255,255,.04); --border:rgba(255,255,255,.09);
  --violet:#8b5cf6; --cyan:#22d3ee; --pink:#f472b6; --green:#34d399; --amber:#fbbf24; --red:#f87171;
  --text:#e7eaf6; --muted:#8b93b0;
}
html, body, [class*="css"], .stApp { font-family:'Space Grotesk',system-ui,sans-serif; }
.stApp{
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(139,92,246,.20), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.13), transparent 55%),
    radial-gradient(700px 600px at 50% 120%, rgba(244,114,182,.08), transparent 60%),
    var(--bg);
}
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.6rem; max-width:1180px; }
h1,h2,h3,h4{ letter-spacing:-.02em; }

/* ---------- hero ---------- */
.hero{ display:flex; align-items:center; gap:18px; margin-bottom:.4rem; }
.orb{ width:54px; height:54px; border-radius:50%; flex:none;
  background:conic-gradient(from 210deg,#8b5cf6,#22d3ee,#f472b6,#8b5cf6);
  box-shadow:0 0 34px rgba(139,92,246,.55), inset 0 0 14px rgba(255,255,255,.35);
  animation:spin 9s linear infinite; position:relative; }
.orb::after{ content:""; position:absolute; inset:9px; border-radius:50%; background:var(--bg); }
@keyframes spin{ to{ transform:rotate(360deg);} }
.brand{ font-size:2.35rem; font-weight:700; line-height:1;
  background:linear-gradient(90deg,#c4b5fd,#67e8f9 55%,#f9a8d4); -webkit-background-clip:text; background-clip:text; color:transparent; }
.tag{ color:var(--muted); font-size:.95rem; margin-top:4px; }

/* ---------- status strip ---------- */
.strip{ display:flex; flex-wrap:wrap; gap:8px; margin:.8rem 0 1.1rem; }
.pill{ font-family:'JetBrains Mono',monospace; font-size:.74rem; color:var(--muted);
  border:1px solid var(--border); background:var(--surface); padding:4px 10px; border-radius:999px; }
.pill b{ color:var(--text); font-weight:500; }
.dot{ display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--green); margin-right:6px; box-shadow:0 0 8px var(--green); }

/* ---------- tabs as pills ---------- */
.stTabs [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--border); }
.stTabs [data-baseweb="tab"]{ height:44px; padding:0 16px; border-radius:12px 12px 0 0; color:var(--muted); font-weight:500; }
.stTabs [aria-selected="true"]{ color:var(--text); background:linear-gradient(180deg,rgba(139,92,246,.18),transparent); }
.stTabs [data-baseweb="tab-highlight"]{ background:linear-gradient(90deg,var(--violet),var(--cyan)); height:3px; border-radius:3px; }

/* ---------- cards ---------- */
.card{ border:1px solid var(--border); background:var(--surface); backdrop-filter:blur(8px);
  border-radius:16px; padding:16px 18px; margin-bottom:12px; transition:border-color .2s, box-shadow .2s; }
.card:hover{ border-color:rgba(139,92,246,.45); box-shadow:0 0 28px rgba(139,92,246,.12); }
.stat{ border:1px solid var(--border); background:var(--surface); border-radius:16px; padding:14px 16px; }
.stat .l{ font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.09em; text-transform:uppercase; color:var(--muted); }
.stat .v{ font-size:1.7rem; font-weight:700; margin-top:2px;
  background:linear-gradient(90deg,#e0e7ff,#a5f3fc); -webkit-background-clip:text; background-clip:text; color:transparent; }
.stat .s{ font-size:.75rem; color:var(--muted); }
.src{ border-left:3px solid var(--border); padding:10px 14px; margin:8px 0; background:rgba(255,255,255,.025); border-radius:0 12px 12px 0; }
.src.cited{ border-left-color:var(--cyan); background:rgba(34,211,238,.06); }
.src .h{ font-family:'JetBrains Mono',monospace; font-size:.74rem; color:var(--muted); margin-bottom:4px; }
.src .t{ font-size:.9rem; color:#cfd4ea; }
.badge{ display:inline-block; font-family:'JetBrains Mono',monospace; font-size:.7rem; padding:2px 8px; border-radius:999px; margin-right:6px; border:1px solid; }
.b-ok{ color:var(--green); border-color:rgba(52,211,153,.5); background:rgba(52,211,153,.08); }
.b-warn{ color:var(--amber); border-color:rgba(251,191,36,.5); background:rgba(251,191,36,.08); }
.b-bad{ color:var(--red); border-color:rgba(248,113,113,.5); background:rgba(248,113,113,.08); }
.b-info{ color:var(--cyan); border-color:rgba(34,211,238,.5); background:rgba(34,211,238,.08); }
.b-mut{ color:var(--muted); border-color:var(--border); }

/* ---------- agent timeline ---------- */
.step{ display:flex; gap:12px; margin:6px 0; }
.step .ic{ width:30px; height:30px; flex:none; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background:var(--surface); border:1px solid var(--border); font-size:.95rem; }
.step .bd{ flex:1; font-size:.88rem; color:#cfd4ea; }
.step .bd code{ font-family:'JetBrains Mono',monospace; font-size:.78rem; color:var(--cyan); background:rgba(34,211,238,.08); padding:1px 6px; border-radius:6px; }
.approve{ border:1px solid rgba(251,191,36,.55); background:rgba(251,191,36,.07); border-radius:16px; padding:14px 18px; margin:10px 0; }

/* ---------- widgets ---------- */
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button{
  border-radius:12px; border:1px solid var(--border); background:var(--surface); color:var(--text); font-weight:500; transition:all .18s; }
.stButton>button:hover, .stFormSubmitButton>button:hover{ border-color:var(--violet); box-shadow:0 0 18px rgba(139,92,246,.35); transform:translateY(-1px); }
.stButton>button[kind="primary"], .stFormSubmitButton>button[kind="primary"]{
  background:linear-gradient(90deg,#7c3aed,#06b6d4); border:none; color:white; }
[data-testid="stChatMessage"]{ border:1px solid var(--border); background:var(--surface); border-radius:16px; padding:12px 16px; }
[data-testid="stSidebar"]{ background:linear-gradient(180deg,#0b1020,#070b14); border-right:1px solid var(--border); }
textarea, input{ border-radius:12px !important; }
[data-testid="stExpander"]{ border:1px solid var(--border); border-radius:14px; background:var(--surface); }
code{ font-family:'JetBrains Mono',monospace; }
hr{ border-color:var(--border); }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(subtitle: str = "Intelligent Knowledge Assistant") -> None:
    st.markdown(
        f'<div class="hero"><div class="orb"></div><div><div class="brand">OmniAI</div>'
        f'<div class="tag">{esc(subtitle)}</div></div></div>',
        unsafe_allow_html=True,
    )


def strip(items: list[tuple[str, str]]) -> None:
    pills = "".join(f'<span class="pill">{esc(k)} <b>{esc(v)}</b></span>' for k, v in items)
    st.markdown(f'<div class="strip"><span class="pill"><span class="dot"></span><b>online</b></span>{pills}</div>', unsafe_allow_html=True)


def stat(label: str, value, sub: str = "") -> str:
    return f'<div class="stat"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div><div class="s">{esc(sub)}</div></div>'


def stats_row(items: list[tuple[str, object, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(stat(label, value, sub), unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="badge b-{kind}">{esc(text)}</span>'


def score_badge(score, label: str, good: float = 0.8, ok: float = 0.5) -> str:
    if score is None:
        return badge(f"{label}: n/a", "mut")
    kind = "ok" if score >= good else "warn" if score >= ok else "bad"
    return badge(f"{label}: {score:.2f}", kind)


def source_card(s: dict) -> str:
    cited = " cited" if s.get("cited") else ""
    scores = []
    if s.get("rerank_score") is not None:
        scores.append(f"rerank {s['rerank_score']:.0f}/10")
    if s.get("dense_score") is not None:
        scores.append(f"dense {s['dense_score']:.2f}")
    if s.get("bm25_score") is not None:
        scores.append(f"bm25 {s['bm25_score']:.2f}")
    head = f"[{s['n']}] {s.get('filename')} · page {s.get('page')} · " + " · ".join(scores)
    mark = badge("cited", "info") if s.get("cited") else ""
    text = esc(s["text"][:420]) + ("…" if len(s["text"]) > 420 else "")
    return f'<div class="src{cited}"><div class="h">{esc(head)} {mark}</div><div class="t">{text}</div></div>'
