"""
Страница 2 — Граф сущностей (PyVis + Plotly)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import streamlit.components.v1 as components
import plotly.express as px
import pandas as pd
import tempfile
import os

from graph.serializer import load_graph
from graph.edges import NodeType, make_doc_node
from database.database import SessionLocal
from database.repository import NewsRepository

st.set_page_config(page_title="Граф сущностей", page_icon="🕸️", layout="wide")

st.title("🕸️ Граф сущностей")

# ─── Цвета узлов ────────────────────────────────────────────────────────────
NODE_COLORS = {
    NodeType.DOC:    "#0277BD",   # синий — документ
    NodeType.WORD:   "#26C6DA",   # голубой — слово
    NodeType.ENTITY: "#66BB6A",   # зелёный — сущность
}
NODE_SIZES = {
    NodeType.DOC: 20, NodeType.WORD: 10, NodeType.ENTITY: 15,
}

@st.cache_resource(ttl=300)
def get_graph():
    return load_graph(max_age_minutes=99999)

G = get_graph()

if G is None:
    st.error("Граф не загружен. Запустите `python scripts/test_graph.py --save`.")
    st.stop()

# ─── Сайдбар ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Настройки")
    depth = st.slider("Глубина обхода", 1, 2, 1)
    show_words = st.checkbox("Показывать слова", value=False)

    # Список doc-узлов для выбора
    news_db = SessionLocal()
    try:
        repo = NewsRepository(news_db)
        sample_news = repo.get_top_by_hotness(limit=100)
    finally:
        news_db.close()

    search_q = st.text_input("Поиск по заголовку", placeholder="введите слово…")
    filtered = [n for n in sample_news if not search_q or search_q.lower() in (n.title or n.text).lower()]

    news_options = {
        f"ID {n.id} — {(n.title or n.text[:55])[:55]}": n.id
        for n in (filtered or sample_news)[:80]
    }
    selected_label = st.selectbox("Новость", list(news_options.keys()))
    news_id = news_options[selected_label]

# ─── Статистика графа ────────────────────────────────────────────────────────
st.markdown("### Общая статистика графа")
type_count: dict[str, int] = {}
for _, data in G.nodes(data=True):
    t = data.get("type", "unknown")
    type_count[t] = type_count.get(t, 0) + 1

edge_type_count: dict[str, int] = {}
for _, _, data in G.edges(data=True):
    t = str(data.get("etype", data.get("type", "unknown")))
    edge_type_count[t] = edge_type_count.get(t, 0) + 1

EDGE_LABELS = {
    "EdgeType.DW": "doc→слово (TF-IDF)",
    "EdgeType.WW": "слово↔слово (PMI)",
    "EdgeType.DD": "doc↔doc (cos sim)",
    "EdgeType.DE": "doc→сущность",
    "EdgeType.EE": "сущность↔сущность",
    "dw": "doc→слово (TF-IDF)",
    "ww": "слово↔слово (PMI)",
    "dd": "doc↔doc (cos sim)",
    "de": "doc→сущность",
    "ee": "сущность↔сущность",
}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Всего узлов", G.number_of_nodes())
c2.metric("Всего рёбер", G.number_of_edges())
c3.metric("Документов", type_count.get(NodeType.DOC, 0))
c4.metric("Сущностей", type_count.get(NodeType.ENTITY, 0))

# ─── Типы рёбер ────────────────────────────────────────────────────────────
with st.expander("Распределение рёбер по типам"):
    df_e = pd.DataFrame([
        {"Тип": EDGE_LABELS.get(k, k), "Кол-во": v}
        for k, v in edge_type_count.items()
    ])
    fig_e = px.bar(
        df_e.sort_values("Кол-во", ascending=False),
        x="Тип", y="Кол-во",
        color="Кол-во",
        color_continuous_scale=["#B3E5FC", "#0277BD"],
        text_auto=True,
    )
    fig_e.update_layout(
        coloraxis_showscale=False, plot_bgcolor="white",
        paper_bgcolor="white", margin=dict(l=0, r=0, t=0, b=0), height=250,
    )
    st.plotly_chart(fig_e, use_container_width=True)

# ─── Подграф одной новости ──────────────────────────────────────────────────
st.markdown(f"### Подграф: новость ID {news_id}")

root = make_doc_node(news_id)
if root not in G:
    st.warning(f"Узел `{root}` не найден в графе. Возможно, граф построен на другой выборке.")
    st.stop()

# BFS
visited = {root}
frontier = {root}
for _ in range(depth):
    nf = set()
    for node in frontier:
        for nbr in G.neighbors(node):
            nd = G.nodes[nbr].get("type", "")
            if not show_words and nd == NodeType.WORD:
                continue
            if nbr not in visited:
                nf.add(nbr)
                visited.add(nbr)
    frontier = nf

sub = G.subgraph(visited)

try:
    from pyvis.network import Network

    net = Network(height="550px", width="100%", bgcolor="#F8FBFF", font_color="#1A237E")
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "stabilization": {
          "enabled": true,
          "iterations": 200,
          "updateInterval": 25,
          "fit": true
        },
        "barnesHut": {
          "gravitationalConstant": -12000,
          "centralGravity": 0.4,
          "springLength": 100,
          "springConstant": 0.04,
          "damping": 0.95
        }
      },
      "edges": {"smooth": {"type": "continuous"}},
      "interaction": {"hover": true, "dragNodes": true}
    }
    """)

    for node, data in sub.nodes(data=True):
        ntype = data.get("type", "unknown")
        label = data.get("label", str(node))[:30]
        color = NODE_COLORS.get(ntype, "#BDBDBD")
        size = NODE_SIZES.get(ntype, 10)
        if node == root:
            color = "#F57F17"
            size = 28
        net.add_node(str(node), label=label, color=color, size=size, title=f"{ntype}: {label}")

    for u, v, data in sub.edges(data=True):
        etype = str(data.get("etype", data.get("type", "?")))
        w = float(data.get("weight", 1.0))
        net.add_edge(str(u), str(v), value=w, title=f"{etype} ({w:.2f})")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html", dir=".") as f:
        tmp_path = f.name

    net.save_graph(tmp_path)
    with open(tmp_path, "r", encoding="utf-8") as f:
        html = f.read()
    os.unlink(tmp_path)

    # После стабилизации — отключаем физику чтобы граф не дёргался
    html = html.replace(
        "network.stabilize();",
        "network.stabilize(); network.once('stabilized', function() { network.setOptions({ physics: { enabled: false } }); });",
    )

    # Легенда
    legend_html = """
    <div style="display:flex;gap:16px;margin-bottom:8px;font-size:0.82rem;">
        <span>🟠 Текущая новость</span>
        <span style="color:#0277BD">🔵 Документы</span>
        <span style="color:#26C6DA">🔵 Слова</span>
        <span style="color:#66BB6A">🟢 Сущности</span>
    </div>
    """
    st.markdown(legend_html, unsafe_allow_html=True)
    components.html(html, height=560, scrolling=False)

    # Таблица узлов
    with st.expander(f"Узлы подграфа ({len(sub.nodes())} шт.)"):
        rows = []
        for n, d in sub.nodes(data=True):
            rows.append({"Узел": str(n), "Тип": d.get("type",""), "Метка": d.get("label","")})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

except ImportError:
    st.error("pyvis не установлен. Запустите: pip install pyvis==0.3.2")
