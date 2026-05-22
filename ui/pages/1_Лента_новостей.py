"""
Страница 1 — Лента новостей
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
from datetime import datetime

from database.database import SessionLocal
from database.repository import NewsRepository, SourceRepository

st.set_page_config(page_title="Лента новостей", page_icon="📄", layout="wide")

st.markdown("""
<style>
.news-card {
    background: #F8FBFF;
    border-left: 4px solid #0277BD;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06);
}
.news-card .meta { color: #546E7A; font-size: 0.8rem; margin-bottom: 6px; }
.news-card .headline { font-size: 1rem; font-weight: 600; color: #1A237E; }
.news-card .snippet { color: #37474F; font-size: 0.88rem; margin-top: 4px; }
.badge-high   { background:#E3F2FD; color:#0277BD; padding:2px 8px; border-radius:12px; font-size:0.75rem; font-weight:600; }
.badge-medium { background:#FFF8E1; color:#F57F17; padding:2px 8px; border-radius:12px; font-size:0.75rem; font-weight:600; }
.badge-low    { background:#F3F3F3; color:#78909C; padding:2px 8px; border-radius:12px; font-size:0.75rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.title("📄 Лента новостей")

# ─── Данные ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def load_news(source_filter, limit):
    db = SessionLocal()
    try:
        repo = NewsRepository(db)
        srep = SourceRepository(db)
        sources = srep.get_all()
        if source_filter and source_filter != "Все":
            items = repo.get_by_source(source_filter, limit=limit)
        else:
            items = repo.get_all(limit=limit)
        # Конвертируем в словари, чтобы @st.cache_data мог сериализовать
        result = []
        for n in items:
            result.append({
                "id": n.id, "source": n.source, "title": n.title,
                "text": n.text, "published_at": n.published_at,
                "hotness": n.hotness, "cluster_id": n.cluster_id,
            })
        return result, [s.name for s in sources]
    finally:
        db.close()

# ─── Сайдбар ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Фильтры")
    limit = st.slider("Кол-во новостей", 10, 500, 100, step=10)

    # Строим маппинг: отображаемое имя → tg_channel без @
    _db = SessionLocal()
    try:
        _src = SourceRepository(_db).get_all()
        src_map = {"Все": None}
        for s in _src:
            if s.tg_channel:
                src_map[s.name] = s.tg_channel.lstrip("@")
    finally:
        _db.close()

    source_label = st.selectbox("Источник", list(src_map.keys()))
    source_filter = src_map[source_label]   # None или "tass_agency"
    sort_by = st.radio("Сортировка", ["По дате", "По hotness"], horizontal=True)
    show_mode = st.radio("Отображение", ["Карточки", "Таблица"], horizontal=True)

news_list, _ = load_news(source_filter or "Все", limit)

if not news_list:
    st.warning("Нет новостей для выбранных фильтров.")
    st.stop()

if sort_by == "По hotness":
    news_list = sorted(news_list, key=lambda n: n["hotness"], reverse=True)
else:
    news_list = sorted(news_list, key=lambda n: n["published_at"] or datetime.min, reverse=True)

# ─── Статистика ─────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("Найдено новостей", len(news_list))
c2.metric("Средний hotness", f"{sum(n['hotness'] for n in news_list)/len(news_list):.3f}")
c3.metric("Макс. hotness", f"{max(n['hotness'] for n in news_list):.3f}")

st.markdown("---")

def hotness_badge(h: float) -> str:
    if h >= 0.5:
        return f'<span class="badge-high">🔥 {h:.3f}</span>'
    elif h >= 0.3:
        return f'<span class="badge-medium">📈 {h:.3f}</span>'
    else:
        return f'<span class="badge-low">· {h:.3f}</span>'

# ─── Отображение ────────────────────────────────────────────────────────────
if show_mode == "Карточки":
    for news in news_list:
        date_str = news["published_at"].strftime("%d %b %Y, %H:%M") if news["published_at"] else "—"
        headline = news["title"] or news["text"][:100]
        snippet = news["text"][:200] + "…" if len(news["text"]) > 200 else news["text"]

        st.markdown(f"""
        <div class="news-card">
            <div class="meta">
                <b>{news["source"]}</b> · {date_str} · ID: {news["id"]}
                &nbsp;&nbsp;{hotness_badge(news["hotness"])}
            </div>
            <div class="headline">{headline}</div>
            <div class="snippet">{snippet}</div>
        </div>
        """, unsafe_allow_html=True)
else:
    rows = []
    for n in news_list:
        rows.append({
            "ID": n["id"],
            "Источник": n["source"],
            "Заголовок": (n["title"] or n["text"][:80]) + "…",
            "Дата": n["published_at"].strftime("%d.%m.%Y %H:%M") if n["published_at"] else "—",
            "Hotness": round(n["hotness"], 4),
            "Кластер": n["cluster_id"],
        })
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Hotness": st.column_config.ProgressColumn(
                "Hotness", min_value=0, max_value=1, format="%.3f"
            )
        },
    )
