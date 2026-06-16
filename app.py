"""
Streamlit web application for the RAG system.
"""

import streamlit as st
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config import Config
from src.dense_index import DenseIndex
from src.bm25_index import BM25Index
from src.embeddings import OllamaEmbeddings
from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.ollama_llm import OllamaLLM
from src.rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title="RAG with Hybrid Search + Reranker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_indexes():
    """Load indexes and models (cached)."""
    with st.spinner("Loading indexes and models..."):
        embeddings_client = OllamaEmbeddings()
        
        dense_index = DenseIndex(embeddings_client)
        dense_index.load_index()
        
        bm25_index = BM25Index()
        bm25_index.load_index()
        
        return dense_index, bm25_index, embeddings_client


@st.cache_resource
def initialize_rag(_dense_index, _bm25_index, use_reranker=True):
    """Initialize RAG pipeline (cached)."""
    with st.spinner("Initializing RAG pipeline..."):
        hybrid_search = HybridSearch(_dense_index, _bm25_index)
        reranker = Reranker() if use_reranker else None
        llm = OllamaLLM()
        
        rag = RAGPipeline(
            hybrid_search=hybrid_search,
            reranker=reranker,
            llm=llm,
            use_reranker=use_reranker
        )
        
        return rag, hybrid_search


def render_ranked_results(title: str, subtitle: str, tuples_or_chunks, score_label: str = "Score"):
    """Render a compact ranked result list for the UI."""
    st.markdown(f"**{title}**")
    st.caption(subtitle)

    if not tuples_or_chunks:
        st.info("No results returned.")
        return

    for idx, item in enumerate(tuples_or_chunks, 1):
        if isinstance(item, tuple):
            chunk, score, rank = item
            score_text = f"{score_label}: {score:.4f}"
        else:
            chunk = item
            score = chunk.get("hybrid_score") or chunk.get("reranker_score")
            score_text = f"{score_label}: {score:.4f}" if isinstance(score, (int, float)) else None

        meta_bits = [chunk.get("category", "N/A"), chunk.get("doc_id", "N/A")]
        if score_text:
            meta_bits.append(score_text)

        st.markdown(f"{idx}. **{chunk.get('title', 'Untitled')}**")
        st.caption(" | ".join(meta_bits))


def normalize_stage_results(stage_results, score_keys=("hybrid_score", "reranker_score")):
    """Convert dense/BM25/hybrid/rerank outputs into a uniform structure."""
    normalized = []

    for idx, item in enumerate(stage_results, 1):
        if isinstance(item, tuple):
            chunk, score, rank = item
            score_value = float(score)
            rank_value = rank
        else:
            chunk = item
            rank_value = item.get("final_rank") or item.get("dense_rank") or item.get("bm25_rank") or idx
            score_value = None
            for score_key in score_keys:
                value = item.get(score_key)
                if isinstance(value, (int, float)):
                    score_value = float(value)
                    break

        normalized.append({
            "chunk_id": chunk.get("chunk_id"),
            "doc_id": chunk.get("doc_id"),
            "title": chunk.get("title", "Untitled"),
            "category": chunk.get("category", "N/A"),
            "text": chunk.get("text", ""),
            "score": score_value,
            "rank": rank_value,
        })

    return normalized


def dedupe_by_doc(records, limit=None):
    """Keep only the best (first-ranked) chunk per document so a stage shows
    distinct documents instead of repeated chunks of the same doc."""
    seen = set()
    distinct = []
    for record in records:
        doc_id = record.get("doc_id")
        if doc_id in seen:
            continue
        seen.add(doc_id)
        distinct.append(record)
        if limit and len(distinct) >= limit:
            break
    return distinct


# ---------------------------------------------------------------------------
# Retrieval flow visualization
# ---------------------------------------------------------------------------

# Stage color palette (kept consistent everywhere so nothing looks "mixed up")
STAGE_COLORS = {
    "dense": "#0ea5e9",     # sky  – semantic
    "bm25": "#f59e0b",      # amber – keyword
    "hybrid": "#6366f1",    # indigo – fusion
    "reranker": "#10b981",  # emerald – rerank
    "answer": "#111827",
    "up": "#16a34a",
    "down": "#dc2626",
    "muted": "#9ca3af",
}


def _short_title(title: str, length: int = 46) -> str:
    title = title or "Untitled"
    return title if len(title) <= length else title[: length - 1] + "…"


def _rank_map(records):
    """Map doc_id -> {rank, score, title, category} (first occurrence wins)."""
    out = {}
    for idx, record in enumerate(records, 1):
        doc_id = record.get("doc_id")
        if doc_id and doc_id not in out:
            out[doc_id] = {
                "rank": idx,
                "score": record.get("score"),
                "title": record.get("title", "Untitled"),
                "category": record.get("category", "N/A"),
            }
    return out


def render_pipeline_header(retrieval_mode: str, use_reranker: bool):
    """Render only the stages that are active for the selected retrieval mode."""
    show_dense = retrieval_mode in ("Dense Only", "Hybrid", "Hybrid + Reranker")
    show_bm25 = retrieval_mode in ("BM25 Only", "Hybrid", "Hybrid + Reranker")
    show_rrf = retrieval_mode in ("Hybrid", "Hybrid + Reranker")
    show_reranker = use_reranker and retrieval_mode == "Hybrid + Reranker"

    def chip(icon, label, sub, active, color):
        opacity = "1" if active else "0.3"
        badge = "" if active else " <span style='font-size:0.62rem;color:#9ca3af'>(off)</span>"
        return (
            f"<div style='flex:1;min-width:78px;text-align:center;opacity:{opacity}'>"
            f"<div style='font-size:1.4rem;line-height:1.4rem'>{icon}</div>"
            f"<div style='font-weight:700;color:{color};font-size:0.86rem'>{label}{badge}</div>"
            f"<div style='font-size:0.68rem;color:#6b7280'>{sub}</div>"
            f"</div>"
        )

    def link(symbol):
        return f"<div style='align-self:center;color:#cbd5e1;font-size:1.1rem;padding:0 2px'>{symbol}</div>"

    parts = []
    parts.append(chip("🧠", "Dense", "semantic vectors", show_dense, STAGE_COLORS["dense"]))
    if show_bm25:
        parts.extend([link("＋"), chip("🔑", "BM25", "exact keywords", True, STAGE_COLORS["bm25"])])
    if show_rrf:
        parts.extend([link("→"), chip("🔀", "RRF Fusion", "merge ranks", True, STAGE_COLORS["hybrid"])])
    if show_reranker:
        parts.extend([link("→"), chip("🎯", "Reranker", "cross-encoder", True, STAGE_COLORS["reranker"])])
    parts.extend([link("→"), chip("💬", "Answer", "local LLM", True, STAGE_COLORS["answer"])])
    st.markdown(
        "<div style='display:flex;gap:4px;flex-wrap:wrap;align-items:stretch;"
        "padding:12px 8px;border:1px solid #e5e7eb;border-radius:10px;background:#fafafa'>"
        + "".join(parts)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_journey_table(dense_records, bm25_records, hybrid_records, reranked_records, use_reranker):
    """One row per document, traced left→right through every retrieval stage."""
    dmap = _rank_map(dense_records)
    bmap = _rank_map(bm25_records)
    hmap = _rank_map(hybrid_records)
    rmap = _rank_map(reranked_records) if use_reranker else {}

    titles = {}
    for stage_map in (dmap, bmap, hmap, rmap):
        for doc_id, info in stage_map.items():
            titles.setdefault(doc_id, info["title"])

    all_ids = set(dmap) | set(bmap) | set(hmap) | set(rmap)
    if not all_ids:
        st.info("No retrieval results to visualize.")
        return

    final_map = rmap if (use_reranker and rmap) else hmap

    def sort_key(doc_id):
        if doc_id in final_map:
            return (0, final_map[doc_id]["rank"])
        if doc_id in hmap:
            return (1, hmap[doc_id]["rank"])
        firsts = [m[doc_id]["rank"] for m in (dmap, bmap) if doc_id in m]
        return (2, min(firsts) if firsts else 99)

    ordered = sorted(all_ids, key=sort_key)

    def pill(text, color):
        return (
            f"<span style='display:inline-block;min-width:30px;padding:1px 7px;border-radius:999px;"
            f"background:{color}1a;color:{color};font-weight:700;font-size:0.78rem'>{text}</span>"
        )

    def dash():
        return f"<span style='color:{STAGE_COLORS['muted']}'>—</span>"

    headers = ["#", "Document", "Found by", "🧠 Dense", "🔑 BM25", "🔀 Hybrid"]
    if use_reranker:
        headers += ["🎯 Reranker", "Move"]

    head_html = "".join(
        f"<th style='text-align:left;padding:6px 8px;font-size:0.76rem;color:#374151;"
        f"border-bottom:2px solid #e5e7eb;white-space:nowrap'>{h}</th>"
        for h in headers
    )

    rows_html = ""
    for position, doc_id in enumerate(ordered, 1):
        in_d, in_b = doc_id in dmap, doc_id in bmap
        if in_d and in_b:
            origin = pill("Both", STAGE_COLORS["hybrid"])
        elif in_d:
            origin = pill("Semantic", STAGE_COLORS["dense"])
        elif in_b:
            origin = pill("Keyword", STAGE_COLORS["bm25"])
        else:
            origin = pill("Fused", STAGE_COLORS["muted"])

        d_cell = pill(f"#{dmap[doc_id]['rank']}", STAGE_COLORS["dense"]) if in_d else dash()
        b_cell = pill(f"#{bmap[doc_id]['rank']}", STAGE_COLORS["bm25"]) if in_b else dash()
        h_cell = pill(f"#{hmap[doc_id]['rank']}", STAGE_COLORS["hybrid"]) if doc_id in hmap else dash()

        cells = [d_cell, b_cell, h_cell]
        in_final = doc_id in final_map
        if use_reranker:
            if doc_id in rmap:
                r_cell = pill(f"#{rmap[doc_id]['rank']}", STAGE_COLORS["reranker"])
                if doc_id in hmap:
                    delta = hmap[doc_id]["rank"] - rmap[doc_id]["rank"]
                    if delta > 0:
                        move = f"<span style='color:{STAGE_COLORS['up']};font-weight:700'>▲ +{delta}</span>"
                    elif delta < 0:
                        move = f"<span style='color:{STAGE_COLORS['down']};font-weight:700'>▼ {delta}</span>"
                    else:
                        move = f"<span style='color:{STAGE_COLORS['muted']}'>● 0</span>"
                else:
                    move = f"<span style='color:{STAGE_COLORS['up']};font-weight:700'>✚ new</span>"
            else:
                r_cell = dash()
                move = (
                    f"<span style='color:{STAGE_COLORS['down']};font-weight:700'>✕ dropped</span>"
                    if doc_id in hmap else dash()
                )
            cells += [r_cell, move]

        # Highlight rows that make it into the final answer context
        row_bg = "#ecfdf5" if in_final else ("#ffffff" if position % 2 else "#fafafa")
        left_border = f"3px solid {STAGE_COLORS['reranker']}" if in_final else "3px solid transparent"
        title_html = (
            f"<div style='font-weight:600;color:#111827;font-size:0.84rem'>{_short_title(titles.get(doc_id, doc_id))}</div>"
            f"<div style='font-size:0.68rem;color:#9ca3af'>{doc_id}</div>"
        )

        cell_style = "padding:6px 8px;font-size:0.82rem;border-bottom:1px solid #f1f5f9;vertical-align:middle"
        rows_html += (
            f"<tr style='background:{row_bg};border-left:{left_border}'>"
            f"<td style='{cell_style};color:#6b7280;font-weight:700'>{position}</td>"
            f"<td style='{cell_style}'>{title_html}</td>"
            f"<td style='{cell_style}'>{origin}</td>"
            + "".join(f"<td style='{cell_style};text-align:center'>{c}</td>" for c in cells)
            + "</tr>"
        )

    st.markdown(
        "<table style='width:100%;border-collapse:collapse;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden'>"
        f"<thead><tr style='background:#f8fafc'>{head_html}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        "<div style='font-size:0.72rem;color:#6b7280;margin-top:6px'>"
        "Green rows = documents passed into the final answer context. "
        "<b>Move</b> = position change made by the reranker vs. the fused (Hybrid) ranking."
        "</div>",
        unsafe_allow_html=True,
    )


def render_flow_highlights(dense_records, bm25_records, hybrid_records, reranked_records, use_reranker):
    """Plain-English call-outs explaining what each stage uniquely contributed."""
    dmap = _rank_map(dense_records)
    bmap = _rank_map(bm25_records)
    hmap = _rank_map(hybrid_records)
    rmap = _rank_map(reranked_records) if use_reranker else {}

    messages = []

    # Keyword-only catch: top BM25 doc that dense missed entirely
    keyword_only = [d for d in sorted(bmap, key=lambda x: bmap[x]["rank"]) if d not in dmap]
    if keyword_only:
        doc_id = keyword_only[0]
        messages.append(("🔑", STAGE_COLORS["bm25"],
                         f"<b>BM25 (keywords)</b> surfaced <i>{_short_title(bmap[doc_id]['title'])}</i> via an exact term that "
                         f"semantic search ranked outside its top results."))

    # Semantic-only catch: top dense doc that BM25 missed entirely
    semantic_only = [d for d in sorted(dmap, key=lambda x: dmap[x]["rank"]) if d not in bmap]
    if semantic_only:
        doc_id = semantic_only[0]
        messages.append(("🧠", STAGE_COLORS["dense"],
                         f"<b>Dense (meaning)</b> found <i>{_short_title(dmap[doc_id]['title'])}</i> by intent, even though it "
                         f"shares few exact words with the query."))

    # Reranker action: biggest promotion and any drop
    if use_reranker and rmap:
        moves = []
        for doc_id in rmap:
            if doc_id in hmap:
                moves.append((hmap[doc_id]["rank"] - rmap[doc_id]["rank"], doc_id))
        promotions = sorted([m for m in moves if m[0] > 0], reverse=True)
        if promotions:
            delta, doc_id = promotions[0]
            messages.append(("🎯", STAGE_COLORS["reranker"],
                             f"<b>Reranker</b> promoted <i>{_short_title(rmap[doc_id]['title'])}</i> by {delta} place(s) — it "
                             f"judged this the most relevant answer after a closer read."))
        dropped = [d for d in hmap if d not in rmap]
        if dropped:
            doc_id = sorted(dropped, key=lambda x: hmap[x]["rank"])[0]
            messages.append(("✂️", STAGE_COLORS["down"],
                             f"<b>Reranker</b> dropped <i>{_short_title(hmap[doc_id]['title'])}</i> — a keyword match that "
                             f"didn't actually answer the question."))

    if not messages:
        st.caption("All stages agreed on the top results for this query.")
        return

    for icon, color, text in messages:
        st.markdown(
            f"<div style='display:flex;gap:8px;align-items:flex-start;padding:8px 10px;margin-bottom:6px;"
            f"border-left:4px solid {color};background:{color}0d;border-radius:6px'>"
            f"<div style='font-size:1.1rem'>{icon}</div><div style='font-size:0.86rem;color:#1f2937'>{text}</div></div>",
            unsafe_allow_html=True,
        )


def _snippet(text: str, length: int = 160) -> str:
    text = (text or "").replace("\n", " ").strip()
    text = " ".join(text.split())
    if not text:
        return "<i>(no text)</i>"
    return text if len(text) <= length else text[: length - 1] + "…"


def _chunk_card(record, color, idx, carried_from=None):
    """One chunk shown as a readable card with its text preview."""
    score = record.get("score")
    score_txt = (
        f"<span style='font-size:0.7rem;color:{color};font-weight:700'>score {score:.3f}</span>"
        if isinstance(score, (int, float)) else ""
    )
    badge = ""
    if carried_from:
        badge = (
            f"<span style='font-size:0.62rem;background:{carried_from[1]}1a;color:{carried_from[1]};"
            f"padding:1px 6px;border-radius:999px;font-weight:700;margin-left:6px'>{carried_from[0]}</span>"
        )
    return (
        f"<div style='display:flex;gap:8px;padding:8px 10px;margin:5px 0;background:#fff;"
        f"border:1px solid #e5e7eb;border-left:3px solid {color};border-radius:7px'>"
        f"<div style='font-weight:800;color:{color};font-size:0.8rem;min-width:20px'>{idx}</div>"
        f"<div style='flex:1'>"
        f"<div style='font-weight:600;color:#111827;font-size:0.82rem'>{_short_title(record.get('title',''))}{badge}</div>"
        f"<div style='font-size:0.74rem;color:#4b5563;margin:2px 0'>{_snippet(record.get('text',''))}</div>"
        f"<div style='font-size:0.66rem;color:#9ca3af'>{record.get('doc_id','')} · {record.get('category','')} &nbsp; {score_txt}</div>"
        f"</div></div>"
    )


def _stage_header(num, icon, title, subtitle, color, count):
    return (
        f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:2px'>"
        f"<div style='width:28px;height:28px;border-radius:50%;background:{color};color:#fff;"
        f"display:flex;align-items:center;justify-content:center;font-weight:800;font-size:0.85rem'>{num}</div>"
        f"<div style='font-size:1.05rem'>{icon}</div>"
        f"<div style='font-weight:700;color:{color};font-size:0.98rem'>{title}</div>"
        f"<div style='font-size:0.72rem;background:{color}1a;color:{color};padding:1px 8px;"
        f"border-radius:999px;font-weight:700'>{count} chunk{'s' if count != 1 else ''}</div>"
        f"<div style='font-size:0.74rem;color:#6b7280'>{subtitle}</div>"
        f"</div>"
    )


def _arrow(label):
    return (
        f"<div style='text-align:center;color:#cbd5e1;margin:2px 0'>"
        f"<span style='font-size:1.1rem'>↓</span> "
        f"<span style='font-size:0.7rem;color:#9ca3af'>{label}</span></div>"
    )


def render_stage_pipeline(retrieval_mode, dense_records, bm25_records, hybrid_records, reranked_records, use_reranker, answer):
    """Top-to-bottom pipeline: show the actual chunks flowing through each stage."""
    dense_ids = {r["doc_id"] for r in dense_records}
    bm25_ids = {r["doc_id"] for r in bm25_records}
    show_dense = retrieval_mode in ("Dense Only", "Hybrid", "Hybrid + Reranker")
    show_bm25 = retrieval_mode in ("BM25 Only", "Hybrid", "Hybrid + Reranker")
    show_rrf = retrieval_mode in ("Hybrid", "Hybrid + Reranker")
    show_reranker = use_reranker and retrieval_mode == "Hybrid + Reranker"

    stage_num = 1
    if show_dense:
        st.markdown(
            _stage_header(stage_num, "🧠", "Dense retrieval", "semantic vector search", STAGE_COLORS["dense"], len(dense_records)),
            unsafe_allow_html=True,
        )
        html = "".join(_chunk_card(r, STAGE_COLORS["dense"], i) for i, r in enumerate(dense_records, 1))
        st.markdown(f"<div>{html}</div>", unsafe_allow_html=True)
        stage_num += 1

    if show_dense and show_bm25:
        st.markdown(_arrow("plus, in parallel"), unsafe_allow_html=True)

    if show_bm25:
        st.markdown(
            _stage_header(stage_num, "🔑", "BM25 retrieval", "exact keyword search", STAGE_COLORS["bm25"], len(bm25_records)),
            unsafe_allow_html=True,
        )
        html = "".join(_chunk_card(r, STAGE_COLORS["bm25"], i) for i, r in enumerate(bm25_records, 1))
        st.markdown(f"<div>{html}</div>", unsafe_allow_html=True)
        stage_num += 1

    if show_rrf:
        st.markdown(_arrow("merge both lists with RRF"), unsafe_allow_html=True)
        st.markdown(
            _stage_header(stage_num, "🔀", "RRF fusion", "what survives after combining", STAGE_COLORS["hybrid"], len(hybrid_records)),
            unsafe_allow_html=True,
        )
        cards = []
        for i, r in enumerate(hybrid_records, 1):
            in_d, in_b = r["doc_id"] in dense_ids, r["doc_id"] in bm25_ids
            if in_d and in_b:
                origin = ("from both", STAGE_COLORS["hybrid"])
            elif in_b:
                origin = ("from BM25", STAGE_COLORS["bm25"])
            elif in_d:
                origin = ("from Dense", STAGE_COLORS["dense"])
            else:
                origin = ("fused", STAGE_COLORS["muted"])
            cards.append(_chunk_card(r, STAGE_COLORS["hybrid"], i, carried_from=origin))
        st.markdown(f"<div>{''.join(cards)}</div>", unsafe_allow_html=True)
        stage_num += 1

    if show_reranker and reranked_records:
        st.markdown(_arrow("re-score each chunk against the question"), unsafe_allow_html=True)
        hybrid_rank = {r["doc_id"]: idx for idx, r in enumerate(hybrid_records, 1)}
        st.markdown(
            _stage_header(stage_num, "🎯", "Reranker", "cross-encoder picks the best", STAGE_COLORS["reranker"], len(reranked_records)),
            unsafe_allow_html=True,
        )
        cards = []
        for i, r in enumerate(reranked_records, 1):
            prev = hybrid_rank.get(r["doc_id"])
            if prev is None:
                move = ("✚ new", STAGE_COLORS["up"])
            elif prev - i > 0:
                move = (f"▲ +{prev - i}", STAGE_COLORS["up"])
            elif prev - i < 0:
                move = (f"▼ {prev - i}", STAGE_COLORS["down"])
            else:
                move = ("● same", STAGE_COLORS["muted"])
            cards.append(_chunk_card(r, STAGE_COLORS["reranker"], i, carried_from=move))
        st.markdown(f"<div>{''.join(cards)}</div>", unsafe_allow_html=True)
        stage_num += 1

    st.markdown(_arrow("feed these chunks as context to the LLM"), unsafe_allow_html=True)

    # Final stage — LLM answer
    st.markdown(
        _stage_header(stage_num, "💬", "LLM answer", "written from the chunks above", STAGE_COLORS["answer"], 1),
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='padding:12px 14px;background:#f8fafc;border:1px solid #e5e7eb;"
        f"border-left:3px solid {STAGE_COLORS['answer']};border-radius:7px'>",
        unsafe_allow_html=True,
    )
    st.markdown(answer)
    st.markdown("</div>", unsafe_allow_html=True)


def main():
    """Main Streamlit app."""
    
    # Title and description
    st.title("🔍 RAG with Hybrid Search + Reranker")
    st.markdown("""
    Ask questions about AI engineering, RAG systems, LLMOps, MLOps, and more!
    
    This system uses:
    - **Hybrid Search**: Combines dense (semantic) and sparse (keyword) retrieval
    - **Reranking**: Cross-encoder for improved relevance
    - **Local LLM**: Ollama for answer generation (no API costs!)
    """)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        if "retrieval_mode" not in st.session_state:
            st.session_state.retrieval_mode = "Dense Only"

        if st.button("Reset to Dense Only"):
            st.session_state.retrieval_mode = "Dense Only"
            st.session_state.query_input = ""
            st.session_state.query_auto_submit = False
            st.rerun()
        
        retrieval_mode = st.selectbox(
            "Retrieval Mode",
            ["Dense Only", "BM25 Only", "Hybrid", "Hybrid + Reranker"],
            key="retrieval_mode"
        )
        
        st.markdown("---")
        
        st.subheader("Retrieval Settings")
        num_candidates = st.slider(
            "Candidates to retrieve",
            min_value=5,
            max_value=30,
            value=15,
            help="Number of candidates from hybrid search"
        )
        
        final_k = st.slider(
            "Final results",
            min_value=3,
            max_value=10,
            value=5,
            help="Number of final chunks for context"
        )
        
        st.markdown("---")
        
        st.subheader("LLM Settings")
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.1,
            help="Higher = more creative, Lower = more focused"
        )
        
        st.markdown("---")
        
        st.markdown("### 📊 System Info")
        st.info(f"""
        **LLM Model:** {Config.OLLAMA_LLM_MODEL}
        
        **Embed Model:** {Config.OLLAMA_EMBED_MODEL}
        
        **Reranker:** {Config.RERANKER_MODEL.split('/')[-1]}
        """)
    
    # Load indexes
    try:
        dense_index, bm25_index, embeddings_client = load_indexes()
        st.success("✅ Indexes loaded successfully!")
    except FileNotFoundError as e:
        st.error(f"""
        ❌ Indexes not found!
        
        Please build the indexes first:
        ```bash
        python main.py generate-data
        python main.py chunk
        python main.py build-indexes
        ```
        """)
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading indexes: {e}")
        st.stop()
    
    # Initialize RAG based on retrieval mode
    use_reranker = "Reranker" in retrieval_mode
    
    try:
        rag, hybrid_search = initialize_rag(dense_index, bm25_index, use_reranker)
    except Exception as e:
        st.error(f"❌ Error initializing RAG pipeline: {e}")
        st.error("Make sure Ollama is running and models are pulled.")
        st.stop()
    
    # Query input
    st.markdown("---")
    
    if "query_auto_submit" not in st.session_state:
        st.session_state.query_auto_submit = False

    # Example questions
    with st.expander("💡 Example Questions"):
        example_questions = [
            "What is hybrid search in RAG?",
            "Why do we need a reranker after retrieval?",
            "Difference between BM25 and vector search?",
            "When is dense retrieval better than BM25?",
            "How does reranking improve the final ranking?",
            "How does Langfuse help in LLMOps?",
            "What is fallback in LLM serving?",
            "How can computer vision detect defects?",
            "What is the difference between RAG and LLM evaluation?"
        ]
        
        for q in example_questions:
            if st.button(q, key=q):
                st.session_state.query_input = q
                st.session_state.query_auto_submit = True
                st.rerun()

    # Main query input
    with st.form("query_form", clear_on_submit=False):
        query = st.text_input(
            "🎤 Your Question:",
            placeholder="Ask anything about AI engineering, RAG, LLMOps, MLOps...",
            key="query_input"
        )
        submitted = st.form_submit_button("Search")

    should_run = submitted or st.session_state.query_auto_submit
    if should_run:
        st.session_state.query_auto_submit = False

    # Process query only after explicit submit
    if should_run and query.strip():
        with st.spinner("🤔 Processing your question..."):
            try:
                # Get results based on retrieval mode
                if retrieval_mode == "Dense Only":
                    # Dense retrieval only
                    results = dense_index.search(query, top_k=final_k)
                    chunks = [chunk for chunk, score, rank in results]
                    answer = rag.generate_answer(query, chunks, temperature=temperature)
                    sources = chunks
                    
                elif retrieval_mode == "BM25 Only":
                    # BM25 retrieval only
                    results = bm25_index.search(query, top_k=final_k)
                    chunks = [chunk for chunk, score, rank in results]
                    answer = rag.generate_answer(query, chunks, temperature=temperature)
                    sources = chunks
                    
                elif retrieval_mode == "Hybrid":
                    # Hybrid without reranker
                    chunks = hybrid_search.search(query, final_k=final_k)
                    answer = rag.generate_answer(query, chunks, temperature=temperature)
                    sources = chunks
                    
                else:  # Hybrid + Reranker
                    # Full RAG pipeline
                    result = rag.query(
                        query,
                        top_k_candidates=num_candidates,
                        final_k=final_k,
                        return_sources=True,
                        temperature=temperature
                    )
                    answer = result["answer"]
                    sources = result["sources"]

                # Explain the pipeline so users can see what happened.
                st.markdown("---")
                st.markdown("### 🧭 How this answer was built")
                st.caption(
                    f"Retrieval mode: {retrieval_mode}  •  Candidates: {num_candidates}  •  Final context chunks: {final_k}"
                )

                render_pipeline_header(retrieval_mode, use_reranker)

                # Gather up to `display_k` DISTINCT documents per stage. Fetch a
                # larger pool first, then dedupe by doc so repeated chunks of one
                # document don't crowd out the comparison.
                display_k = min(max(final_k, 3), 5)
                pool_k = max(display_k * 4, 12)
                dense_snapshot = dense_index.search(query, top_k=pool_k)
                bm25_snapshot = bm25_index.search(query, top_k=pool_k)
                hybrid_snapshot = hybrid_search.search(query, final_k=pool_k)
                reranked_snapshot = []
                if use_reranker and rag.reranker:
                    rerank_candidates = hybrid_search.search(query, final_k=max(num_candidates, pool_k))
                    reranked_snapshot = rag.reranker.rerank(query, rerank_candidates, top_k=pool_k)
                dense_records = dedupe_by_doc(normalize_stage_results(dense_snapshot, score_keys=("dense_score",)), limit=display_k)
                bm25_records = dedupe_by_doc(normalize_stage_results(bm25_snapshot, score_keys=("bm25_score",)), limit=display_k)
                hybrid_records = dedupe_by_doc(normalize_stage_results(hybrid_snapshot, score_keys=("hybrid_score",)), limit=display_k)
                reranked_records = dedupe_by_doc(normalize_stage_results(reranked_snapshot, score_keys=("reranker_score",)), limit=display_k)

                # Primary, easy-to-read view: the actual chunks flowing
                # top-to-bottom through every stage, ending in the LLM answer.
                st.markdown("")
                render_stage_pipeline(
                    retrieval_mode,
                    dense_records, bm25_records, hybrid_records,
                    reranked_records, use_reranker, answer
                )

                # Optional deeper comparison for power users.
                with st.expander("🔬 Detailed comparison (rank-by-rank table)", expanded=False):
                    st.caption("Each row is one document. Follow it left→right to see where it was found and how its rank changed at every stage.")
                    render_journey_table(dense_records, bm25_records, hybrid_records, reranked_records, use_reranker)
                    st.markdown("**What each stage contributed**")
                    render_flow_highlights(dense_records, bm25_records, hybrid_records, reranked_records, use_reranker)
                
                # Display sources
                st.markdown("---")
                st.markdown(f"### 📚 Sources ({len(sources)})")
                
                for i, source in enumerate(sources, 1):
                    with st.expander(f"Source {i}: {source['title']}", expanded=(i == 1)):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown(f"**Category:** {source['category']}")
                            st.markdown(f"**Doc ID:** {source['doc_id']}")
                            
                        with col2:
                            # Display scores
                            if "reranker_score" in source:
                                st.metric("Reranker Score", f"{source['reranker_score']:.4f}")
                            if "hybrid_score" in source:
                                st.metric("Hybrid Score", f"{source['hybrid_score']:.4f}")
                        
                        # Show text
                        st.markdown("**Content:**")
                        st.text_area(
                            "Source text",
                            source['text'],
                            height=150,
                            key=f"source_{i}",
                            label_visibility="collapsed"
                        )
                        
                        # Show ranking info
                        if "dense_rank" in source or "bm25_rank" in source:
                            rank_info = []
                            if source.get("dense_rank"):
                                rank_info.append(f"Dense: #{source['dense_rank']}")
                            if source.get("bm25_rank"):
                                rank_info.append(f"BM25: #{source['bm25_rank']}")
                            if source.get("final_rank"):
                                rank_info.append(f"Final: #{source['final_rank']}")
                            
                            if rank_info:
                                st.caption("Ranking: " + " | ".join(rank_info))
                
            except Exception as e:
                st.error(f"❌ Error processing query: {e}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with Ollama, Qdrant, BM25, and Sentence Transformers</p>
        <p>No API costs • Fully local • Privacy-friendly</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
