"""
Главная страница — дашборд с ключевыми метриками.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime, timedelta

from database.database import SessionLocal
from database.repository import NewsRepository, SourceRepository
from graph.serializer import load_graph

st.set_page_config(
    page_title="News Graph Analyzer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Стили ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #0277BD 0%, #01579B 100%);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(2,119,189,0.3);
    }
    .metric-card .value { font-size: 2rem; font-weight: 700; }
    .metric-card .label { font-size: 0.85rem; opacity: 0.9; margin-top: 4px; }
    .section-header {
        color: #0277BD;
        font-size: 1.1rem;
        font-weight: 600;
        border-bottom: 2px solid #E8F4FD;
        padding-bottom: 6px;
        margin: 1rem 0 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── Данные ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def get_stats():
    from database.models import News as NewsModel
    db = SessionLocal()
    try:
        repo = NewsRepository(db)
        srep = SourceRepository(db)
        all_news = repo.get_all(limit=9999)
        sources = srep.get_all()
        total_count = db.query(NewsModel).count()
        return all_news, sources, total_count
    finally:
        db.close()

@st.cache_resource(ttl=300)
def get_graph():
    return load_graph(max_age_minutes=99999)

@st.cache_data(ttl=120)
def get_top_hotness(limit: int = 200) -> list:
    """Считает hotness на лету и возвращает топ-10."""
    from analysis.hotness import compute_hotness_batch
    db = SessionLocal()
    try:
        repo = NewsRepository(db)
        news_sample = repo.get_all(limit=limit)
    finally:
        db.close()

    G = get_graph()
    if G is None or not news_sample:
        return []

    scores = compute_hotness_batch(news_sample, G)
    news_by_id = {n.id: n for n in news_sample}
    result = []
    for nid, (score, _) in sorted(scores.items(), key=lambda x: -x[1][0])[:10]:
        n = news_by_id.get(nid)
        if n:
            result.append((n, score))
    return result

# ─── Заголовок ─────────────────────────────────────────────────────────────
st.title("📰 News Graph Analyzer")
st.caption("Анализ финансовых новостей на основе графа знаний")

news_list, sources, total_news_count = get_stats()
G = get_graph()

# ─── Метрики ────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

news_count = total_news_count
source_count = len(sources)
graph_nodes = G.number_of_nodes() if G else 0
graph_edges = G.number_of_edges() if G else 0

# Новостей за последние 24ч
cutoff = datetime.utcnow() - timedelta(hours=24)
recent_count = sum(1 for n in news_list if n.published_at and n.published_at >= cutoff)

metrics = [
    (col1, "", str(news_count), "Новостей в базе"),
    (col2, "", str(source_count), "Источников"),
    (col3, "", str(graph_nodes), "Узлов графа"),
    (col4, "", str(graph_edges), "Рёбер графа"),
    (col5, "", str(recent_count), "За 24 часа"),
]

for col, icon, value, label in metrics:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:1.5rem">{icon}</div>
            <div class="value">{value}</div>
            <div class="label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("")

# ─── Графики ────────────────────────────────────────────────────────────────
left, right = st.columns([3, 2])

with left:
    st.markdown('<div class="section-header">Активность источников</div>', unsafe_allow_html=True)
    if news_list:
        source_counts = {}
        for n in news_list:
            source_counts[n.source] = source_counts.get(n.source, 0) + 1
        df_src = pd.DataFrame(list(source_counts.items()), columns=["Источник", "Новостей"])
        df_src = df_src.sort_values("Новостей", ascending=True)
        fig = px.bar(
            df_src, x="Новостей", y="Источник", orientation="h",
            color="Новостей",
            color_continuous_scale=["#B3E5FC", "#0277BD"],
        )
        fig.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            coloraxis_showscale=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            height=300,
        )
        fig.update_xaxes(showgrid=True, gridcolor="#E8F4FD")
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown('<div class="section-header">Состав графа</div>', unsafe_allow_html=True)
    if G:
        type_count = {}
        for _, data in G.nodes(data=True):
            t = data.get("type", "unknown")
            type_count[t] = type_count.get(t, 0) + 1

        labels = {"doc": "Документы", "word": "Слова", "entity": "Сущности"}
        colors = {"doc": "#0277BD", "word": "#26C6DA", "entity": "#66BB6A"}
        df_g = pd.DataFrame([
            {"Тип": labels.get(k, k), "Узлов": v, "color": colors.get(k, "#999")}
            for k, v in type_count.items()
        ])
        fig2 = px.pie(
            df_g, names="Тип", values="Узлов",
            color_discrete_sequence=list(colors.values()),
            hole=0.45,
        )
        fig2.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300)
        st.plotly_chart(fig2, use_container_width=True)

# ─── Топ новостей ───────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Топ-10 новостей по Hotness</div>', unsafe_allow_html=True)

with st.spinner("Вычисляем hotness…"):
    top_items = get_top_hotness(200)

if top_items:
    rows = []
    for n, score in top_items:
        rows.append({
            "ID": n.id,
            "Источник": n.source,
            "Заголовок": (n.title or n.text[:80]) + "…",
            "Дата": n.published_at.strftime("%d.%m %H:%M") if n.published_at else "—",
            "Hotness": round(score, 4),
        })
    df_top = pd.DataFrame(rows)
    st.dataframe(
        df_top,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Hotness": st.column_config.ProgressColumn(
                "Hotness", min_value=0, max_value=1, format="%.3f"
            )
        },
    )
else:
    st.info("Граф не загружен или нет данных.")
