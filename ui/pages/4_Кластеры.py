"""
Страница 4 — Кластеры документов
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from collections import defaultdict

from database.database import SessionLocal
from database.repository import NewsRepository
from graph.serializer import load_graph
from graph.edges import NodeType

st.set_page_config(page_title="Кластеры", page_icon="🗂️", layout="wide")

st.title("🗂️ Кластеры документов")
st.markdown("""
<style>
.cluster-header {
    background: linear-gradient(90deg, #0277BD, #26C6DA);
    color: white;
    padding: 8px 16px;
    border-radius: 8px;
    font-weight: 600;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(ttl=300)
def get_graph():
    return load_graph(max_age_minutes=99999)

@st.cache_data(ttl=60)
def load_news(limit):
    db = SessionLocal()
    try:
        return NewsRepository(db).get_all(limit=limit)
    finally:
        db.close()

G = get_graph()
if G is None:
    st.error("Граф не загружен. Запустите `python scripts/test_graph.py --save`.")
    st.stop()

# ─── Сайдбар ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Параметры")
    doc_limit = st.slider("Документов для кластеризации", 20, 300, 100, step=10)
    auto_k = st.checkbox("Автоопределение числа кластеров (eigengap)", value=True)
    if not auto_k:
        n_clusters = st.slider("Число кластеров", 2, 20, 5)
    else:
        n_clusters = None

# ─── Кластеризация ───────────────────────────────────────────────────────────
if st.button("Кластеризовать", type="primary"):
    with st.spinner("Spectral Clustering…"):
        from analysis.clustering import cluster_documents

        news_ids = []
        for node, data in G.nodes(data=True):
            if data.get("type") == NodeType.DOC:
                nid = data.get("news_id")
                if nid is not None:
                    news_ids.append(nid)

        news_ids = news_ids[:doc_limit]
        assignments = cluster_documents(G, news_ids=news_ids, n_clusters=n_clusters)

    if not assignments:
        st.warning("Нет результатов кластеризации.")
        st.stop()

    # Загружаем метаданные
    news_list = load_news(doc_limit * 2)
    news_by_id = {n.id: n for n in news_list}

    grouped: dict[int, list[int]] = defaultdict(list)
    for nid, cid in assignments.items():
        grouped[cid].append(nid)

    n_k = len(grouped)
    cluster_sizes = {cid: len(nids) for cid, nids in grouped.items()}

    # ─── Метрики ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Документов", len(assignments))
    c2.metric("Кластеров", n_k)
    c3.metric("Макс. размер", max(cluster_sizes.values()))
    c4.metric("Мин. размер", min(cluster_sizes.values()))

    # ─── Treemap ──────────────────────────────────────────────────────────────
    st.markdown("### Распределение по кластерам")
    rows_tm = []
    for cid, nids in sorted(grouped.items()):
        for nid in nids:
            n = news_by_id.get(nid)
            rows_tm.append({
                "Кластер": f"Кластер {cid}",
                "Новость": f"ID {nid}",
                "Источник": n.source if n else "—",
                "Размер": 1,
            })

    df_tm = pd.DataFrame(rows_tm)

    col_chart, col_pie = st.columns(2)

    with col_chart:
        df_sizes = pd.DataFrame(
            [{"Кластер": f"K{cid}", "Документов": sz}
             for cid, sz in sorted(cluster_sizes.items())]
        )
        fig_bar = px.bar(
            df_sizes, x="Кластер", y="Документов",
            color="Документов",
            color_continuous_scale=["#B3E5FC", "#0277BD"],
            text_auto=True,
        )
        fig_bar.update_layout(
            coloraxis_showscale=False,
            plot_bgcolor="white", paper_bgcolor="white",
            margin=dict(l=0, r=0, t=10, b=0), height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_pie:
        fig_pie = px.pie(
            df_sizes, names="Кластер", values="Документов",
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.Blues_r[:n_k + 1],
        )
        fig_pie.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=300)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ─── Источники в кластерах ────────────────────────────────────────────────
    st.markdown("### Источники по кластерам")
    src_data = []
    for cid, nids in sorted(grouped.items()):
        for nid in nids:
            n = news_by_id.get(nid)
            src_data.append({"Кластер": f"K{cid}", "Источник": n.source if n else "—"})

    df_src = pd.DataFrame(src_data)
    df_src_grp = df_src.groupby(["Кластер", "Источник"]).size().reset_index(name="Кол-во")
    fig_stk = px.bar(
        df_src_grp, x="Кластер", y="Кол-во", color="Источник",
        color_discrete_sequence=px.colors.qualitative.Set2,
        barmode="stack",
    )
    fig_stk.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=0, r=0, t=10, b=0), height=320,
    )
    st.plotly_chart(fig_stk, use_container_width=True)

    # ─── Карточки кластеров ───────────────────────────────────────────────────
    st.markdown("### Содержимое кластеров")
    for cid in sorted(grouped.keys()):
        nids = grouped[cid]
        with st.expander(f"Кластер {cid}  ({len(nids)} документов)"):
            rows = []
            for nid in nids:
                n = news_by_id.get(nid)
                if n:
                    rows.append({
                        "ID": n.id,
                        "Источник": n.source,
                        "Заголовок": (n.title or n.text[:80])[:80],
                        "Дата": n.published_at.strftime("%d.%m %H:%M") if n.published_at else "—",
                        "Hotness": round(n.hotness, 3),
                    })
            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Hotness": st.column_config.ProgressColumn(
                            "Hotness", min_value=0, max_value=1, format="%.3f"
                        )
                    },
                )
else:
    st.info("Настройте параметры и нажмите **Кластеризовать**.")
