"""
app.py — Sports Nutrition RAG Pipeline
Run: python3 -m streamlit run app.py
"""

import os
import sys
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))
from src.rag_pipeline import NutritionRAGPipeline, RAGConfig

# ── Page Config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Nutrition Research Assistant",
    page_icon="💪",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* Background gradient */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 40%, #16213e 70%, #0f3460 100%);
    background-attachment: fixed;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    max-width: 800px;
}

/* Title */
h1 {
    color: #ffffff !important;
    font-size: 2.2rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.5px;
}

/* Caption / subtitle */
.stCaption, .stMarkdown p {
    color: #a0aec0 !important;
}

/* Example buttons */
.stButton > button {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 0.75rem !important;
    transition: all 0.2s ease !important;
    text-align: left !important;
}
.stButton > button:hover {
    background: rgba(99,179,237,0.15) !important;
    border-color: #63b3ed !important;
    color: #fff !important;
}

/* Chat messages */
.stChatMessage {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    margin-bottom: 0.75rem !important;
}

/* Source cards */
.source-card {
    background: rgba(99,179,237,0.08);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
}
.source-title {
    color: #63b3ed;
    font-weight: 600;
    font-size: 0.85rem;
}
.source-journal {
    color: #68d391;
    font-size: 0.78rem;
    margin-top: 2px;
}
.source-excerpt {
    color: #a0aec0;
    font-size: 0.78rem;
    margin-top: 6px;
    line-height: 1.5;
}
.credibility-badge {
    display: inline-block;
    background: rgba(104,211,145,0.15);
    border: 1px solid rgba(104,211,145,0.3);
    color: #68d391;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-left: 8px;
}

/* Chat input */
.stChatInput > div {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 12px !important;
}
.stChatInput input {
    color: #fff !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 8px !important;
    color: #a0aec0 !important;
}

/* Stats row */
.stat-box {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 0.6rem 1rem;
    text-align: center;
}
.stat-number {
    color: #63b3ed;
    font-size: 1.4rem;
    font-weight: 700;
}
.stat-label {
    color: #718096;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
            
/* Answer headings — make visible on dark background */
.stChatMessage h1,
.stChatMessage h2,
.stChatMessage h3 {
    color: #e2e8f0 !important;
}

/* All markdown text in chat */
.stChatMessage p,
.stChatMessage li {
    color: #cbd5e0 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────────

st.title("💪 Sports Nutrition Research Assistant")
st.caption("Answers grounded in peer-reviewed PubMed research — no bro-science, no marketing.")

# Stats row
c1, c2, c3 = st.columns(3)
c1.markdown("""<div class='stat-box'>
    <div class='stat-number'>12</div>
    <div class='stat-label'>PubMed Papers</div>
</div>""", unsafe_allow_html=True)
c2.markdown("""<div class='stat-box'>
    <div class='stat-number'>938</div>
    <div class='stat-label'>Research Chunks</div>
</div>""", unsafe_allow_html=True)
c3.markdown("""<div class='stat-box'>
    <div class='stat-number'>3+</div>
    <div class='stat-label'>Sources Per Answer</div>
</div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Source Credibility Map ─────────────────────────────────────────────────────

SOURCE_META = {
    "PMC4445839": {"title": "Sleep Restriction & Testosterone", "journal": "JAMA Internal Medicine", "year": 2011, "type": "RCT"},
    "PMC5828430": {"title": "Protein Intake Meta-Analysis", "journal": "British Journal of Sports Medicine", "year": 2018, "type": "Meta-Analysis"},
    "PMC6566799": {"title": "Leucine & Muscle Protein Synthesis", "journal": "Nutrients", "year": 2019, "type": "Review"},
    "PMC5783752": {"title": "Gut Microbiome & Metabolic Health", "journal": "Cell Metabolism", "year": 2018, "type": "Review"},
    "PMC6041804": {"title": "Dietary Fiber & Gut Microbiota", "journal": "Nutrients", "year": 2018, "type": "Review"},
    "PMC7607993": {"title": "Sulforaphane & Inflammation", "journal": "Molecules", "year": 2020, "type": "Review"},
    "PMC6770193": {"title": "Ultra-Processed Foods & Health", "journal": "BMJ", "year": 2019, "type": "Cohort Study"},
    "PMC6121028": {"title": "Whole Foods vs Inflammation", "journal": "Nutrients", "year": 2018, "type": "Review"},
    "PMC6279907": {"title": "Post-Workout Nutrition", "journal": "Journal of the ISSN", "year": 2017, "type": "Review"},
    "PMC5214805": {"title": "Sleep & Athletic Recovery", "journal": "Sleep Medicine Reviews", "year": 2017, "type": "Review"},
    "PMC5749041": {"title": "Sleep Extension & Performance", "journal": "Sleep", "year": 2018, "type": "RCT"},
    "PMC3678640": {"title": "Sleep & Muscle Recovery", "journal": "Medical Hypotheses", "year": 2013, "type": "Review"},
}

STUDY_TYPE_COLOR = {
    "Meta-Analysis": "#f6ad55",
    "RCT": "#68d391",
    "Cohort Study": "#76e4f7",
    "Review": "#a0aec0",
}

def get_pmc_id(url: str) -> str:
    return url.rstrip("/").split("/")[-1]

def render_sources(sources: list) -> None:
    seen = set()
    unique = []
    for s in sources:
        pid = get_pmc_id(s["source"])
        if pid not in seen:
            seen.add(pid)
            unique.append(s)

    st.markdown(f"**📄 {len(unique)} peer-reviewed sources:**")
    for s in unique:
        pid = get_pmc_id(s["source"])
        meta = SOURCE_META.get(pid, {})
        title = meta.get("title", pid)
        journal = meta.get("journal", "PubMed")
        year = meta.get("year", "")
        study_type = meta.get("type", "Study")
        badge_color = STUDY_TYPE_COLOR.get(study_type, "#a0aec0")

        st.markdown(f"""
        <div class='source-card'>
            <div class='source-title'>
                <a href='{s["source"]}' target='_blank' style='color:#63b3ed;text-decoration:none;'>
                    📑 {title}
                </a>
                <span style='background:rgba(0,0,0,0.2);border:1px solid {badge_color};
                color:{badge_color};border-radius:20px;padding:2px 8px;
                font-size:0.7rem;font-weight:600;margin-left:8px;'>{study_type}</span>
            </div>
            <div class='source-journal'>{journal} · {year}</div>
            <div class='source-excerpt'>{s["excerpt"]}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Example Questions ──────────────────────────────────────────────────────────

st.markdown("**Try an example:**")
EXAMPLES = [
    "What is the dose-response relationship between protein intake and MPS in resistance-trained athletes?",
    "How does sleep restriction below 6 hours affect anabolic hormone profiles in young men?",
    "What mechanisms explain sulforaphane's effect on Nrf2 and inflammatory cytokines?",
    "How does ultra-processed food consumption affect CRP and IL-6 inflammation markers?",
    "What is the evidence for pre- vs post-workout protein timing on hypertrophy outcomes?",
    "How do prebiotic fibers selectively alter Bifidobacterium and Akkermansia abundance?",
]
cols = st.columns(2)
for i, q in enumerate(EXAMPLES):
    if cols[i % 2].button(q, use_container_width=True):
        st.session_state.example_query = q

st.markdown("---")

# ── Chat ───────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading research index...")
def load_pipeline():
    pipeline = NutritionRAGPipeline(RAGConfig())
    index_path = Path("data/faiss_index")
    if not index_path.exists():
        with st.spinner("Building index from PubMed research (first run only, ~2 mins)..."):
            from demo import RESEARCH_URLS
            pipeline.build(data_dir="data/papers", urls=RESEARCH_URLS)
    else:
        pipeline.load_index()
    return pipeline

pipeline = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📄 Sources · ⏱ {msg.get('latency_ms')}ms"):
                render_sources(msg["sources"])

query = st.chat_input("Ask a nutrition or training question...")
if not query and "example_query" in st.session_state:
    query = st.session_state.pop("example_query")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching research..."):
            result = pipeline.query(query)
        st.markdown(result["answer"])
        with st.expander(f"📄 Sources · ⏱ {result['latency_ms']}ms"):
            render_sources(result["sources"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "latency_ms": result["latency_ms"],
    })