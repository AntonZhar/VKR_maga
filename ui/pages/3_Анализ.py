"""
Страница 3 — Анализ: ключевые слова, суммаризация, burst, hotness
"""
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from database.database import SessionLocal
from database.repository import NewsRepository
from graph.serializer import load_graph

st.set_page_config(page_title="Анализ", page_icon="📊", layout="wide")

st.markdown("""
<style>
.tab-desc { color: #546E7A; font-size: 0.88rem; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

st.title("📊 Анализ")

@st.cache_resource(ttl=300)
def get_graph():
    return load_graph(max_age_minutes=99999)

@st.cache_data(ttl=60)
def load_news(limit=200):
    db = SessionLocal()
    try:
        return NewsRepository(db).get_all(limit=limit)
    finally:
        db.close()

@st.cache_data(ttl=300)
def load_all_news_ids():
    """Лёгкий запрос: только id + заголовок/фрагмент для автодополнения."""
    from database.models import News as NewsModel
    db = SessionLocal()
    try:
        rows = db.query(NewsModel.id, NewsModel.title, NewsModel.text).order_by(NewsModel.id.desc()).all()
        return [(r.id, (r.title or r.text or "")[:80]) for r in rows]
    finally:
        db.close()

G = get_graph()
news_list = load_news()
all_ids_data = load_all_news_ids()   # [(id, snippet), ...] — все новости
all_ids_set = {nid for nid, _ in all_ids_data}

if G is None:
    st.error("Граф не загружен. Запустите `python scripts/test_graph.py --save`.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Ключевые слова", "Суммаризация", "Burst Detection", "Hotness"])

# ─── Вкладка 1: Ключевые слова ──────────────────────────────────────────────
with tab1:
    st.markdown('<div class="tab-desc">PageRank-ранжирование слов для конкретной новости на word-подграфе с TF-IDF персонализацией.</div>', unsafe_allow_html=True)

    # Выбор новости
    kw_mode = st.radio(
        "Способ выбора",
        ["Ввести ID", "Выбрать из списка"],
        horizontal=True,
        key="kw_mode",
    )

    selected_news_id = None

    if kw_mode == "Ввести ID":
        col_id_inp, col_k = st.columns([3, 1])
        with col_id_inp:
            id_str = st.text_input(
                "ID новости",
                placeholder="Введите числовой ID (напр. 12345)…",
                key="kw_id_text",
            )
        with col_k:
            top_k = st.number_input("Top-K", min_value=5, max_value=30, value=10, key="kw_k")

        if id_str.strip():
            if not id_str.strip().isdigit():
                st.warning("Введите числовой ID.")
            else:
                typed_id = int(id_str.strip())
                if typed_id in all_ids_set:
                    selected_news_id = typed_id
                    preview = next((t for nid, t in all_ids_data if nid == typed_id), "")
                    st.success(f"Найдено: **ID {typed_id}** — {preview}")
                else:
                    # Показать похожие (начинаются с введённых цифр)
                    matches = [(nid, t) for nid, t in all_ids_data if str(nid).startswith(id_str.strip())]
                    if matches:
                        st.warning(f"ID {typed_id} не найден. Похожие варианты:")
                        for nid, t in matches[:8]:
                            st.markdown(f"- `{nid}` — {t}")
                    else:
                        st.error(f"Новость с ID {typed_id} не найдена в базе данных.")
    else:
        # Selectbox со всеми новостями (Streamlit поддерживает поиск по тексту)
        all_options = [f"ID {nid} — {t}" for nid, t in all_ids_data]
        all_ids_order = [nid for nid, _ in all_ids_data]
        col_sel, col_k = st.columns([4, 1])
        with col_sel:
            sel_label = st.selectbox("Новость", all_options, key="kw_sel")
        with col_k:
            top_k = st.number_input("Top-K", min_value=5, max_value=30, value=10, key="kw_k2")
        sel_idx = all_options.index(sel_label)
        selected_news_id = all_ids_order[sel_idx]

    news_id = selected_news_id

    if st.button("Извлечь ключевые слова", type="primary"):
        if news_id is None:
            st.warning("Выберите или введите корректный ID новости.")
            st.stop()
        with st.spinner("Вычисляем PageRank…"):
            from analysis.keywords import extract_keywords
            kws = extract_keywords(G, news_id, top_k=int(top_k))

        if not kws:
            st.warning("Ключевые слова не найдены. Возможно, эта новость отсутствует в текущем графе.")
        else:
            df_kw = pd.DataFrame(kws)
            df_kw["score"] = df_kw["score"].round(4)

            fig = px.bar(
                df_kw.sort_values("score"),
                x="score", y="word", orientation="h",
                text="score",
                color="score",
                color_continuous_scale=["#B3E5FC", "#0277BD"],
                labels={"word": "Слово", "score": "Score"},
            )
            fig.update_layout(
                coloraxis_showscale=False,
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=0, b=0),
                height=max(300, top_k * 32),
            )
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

            # Исходный текст
            news_obj = next((n for n in news_list if n.id == news_id), None)
            if news_obj is None:
                # Если новость вне первых 200 — загрузим из БД
                db = SessionLocal()
                try:
                    news_obj = NewsRepository(db).get_by_id(news_id)
                finally:
                    db.close()
            if news_obj:
                with st.expander("Исходный текст новости"):
                    st.write(news_obj.text)

# ─── Вкладка 2: Суммаризация ────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="tab-desc">LexRank — извлекательная суммаризация через PageRank на графе предложений.</div>', unsafe_allow_html=True)

    mode = st.radio("Режим", ["Ввести текст вручную", "Взять из базы"], horizontal=True)

    if mode == "Ввести текст вручную":
        text_input = st.text_area(
            "Текст новости",
            height=160,
            placeholder="Вставьте текст новости (минимум 50 символов)…",
        )
        n_sent = st.slider("Предложений в саммари", 1, 7, 3)
        if st.button("Суммаризировать", type="primary"):
            if len(text_input.strip()) < 50:
                st.warning("Текст слишком короткий (минимум 50 символов).")
            else:
                with st.spinner("Строим граф предложений…"):
                    from analysis.summarizer import summarize
                    result = summarize(text_input, n_sentences=n_sent)
                st.success("Готово")
                st.info(result)
    else:
        sum_sel_mode = st.radio(
            "Способ выбора",
            ["Ввести ID", "Выбрать из списка"],
            horizontal=True,
            key="sum_mode",
        )
        sum_news_id = None

        if sum_sel_mode == "Ввести ID":
            sum_id_str = st.text_input(
                "ID новости",
                placeholder="Введите числовой ID (напр. 12345)…",
                key="sum_id_text",
            )
            if sum_id_str.strip():
                if not sum_id_str.strip().isdigit():
                    st.warning("Введите числовой ID.")
                else:
                    typed_id = int(sum_id_str.strip())
                    if typed_id in all_ids_set:
                        sum_news_id = typed_id
                        preview = next((t for nid, t in all_ids_data if nid == typed_id), "")
                        st.success(f"Найдено: **ID {typed_id}** — {preview}")
                    else:
                        matches = [(nid, t) for nid, t in all_ids_data if str(nid).startswith(sum_id_str.strip())]
                        if matches:
                            st.warning(f"ID {typed_id} не найден. Похожие варианты:")
                            for nid, t in matches[:8]:
                                st.markdown(f"- `{nid}` — {t}")
                        else:
                            st.error(f"Новость с ID {typed_id} не найдена в базе данных.")
        else:
            all_sum_options = [f"ID {nid} — {t}" for nid, t in all_ids_data]
            all_sum_ids_order = [nid for nid, _ in all_ids_data]
            sel_sum = st.selectbox("Новость", all_sum_options, key="sum_sel")
            sum_news_id = all_sum_ids_order[all_sum_options.index(sel_sum)]

        n_sent2 = st.slider("Предложений в саммари", 1, 7, 3, key="sum_k")
        if st.button("Суммаризировать", type="primary", key="sum_btn"):
            if sum_news_id is None:
                st.warning("Выберите или введите корректный ID новости.")
                st.stop()
            news_obj = next((n for n in news_list if n.id == sum_news_id), None)
            if news_obj is None:
                db = SessionLocal()
                try:
                    news_obj = NewsRepository(db).get_by_id(sum_news_id)
                finally:
                    db.close()
            if news_obj:
                with st.spinner("Строим граф предложений…"):
                    from analysis.summarizer import summarize
                    result = summarize(news_obj.text, n_sentences=n_sent2)
                st.success("Готово")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Оригинал**")
                    st.write(news_obj.text)
                with col_b:
                    st.markdown("**Саммари**")
                    st.info(result)

# ─── Вкладка 3: Burst Detection ─────────────────────────────────────────────
with tab3:
    st.markdown('<div class="tab-desc">Z-score всплеск упоминаний сущностей в текущем окне vs. исторические данные. Значение нормировано sigmoid.</div>', unsafe_allow_html=True)

    col_thr, col_lim = st.columns(2)
    threshold = col_thr.slider("Порог Z-score", 0.5, 5.0, 2.0, step=0.25)
    burst_limit = col_lim.slider("Новостей для анализа", 50, 500, 200, step=50)

    if st.button("Обнаружить всплески", type="primary"):
        with st.spinner("Анализируем…"):
            from analysis.burst_detection import detect_bursts
            sample = load_news(burst_limit)
            bursts = detect_bursts(sample, threshold=threshold)

        if not bursts:
            st.info(f"Всплесков выше порога {threshold} не найдено.")
        else:
            st.metric("Сущностей с всплеском", len(bursts))

            df_b = pd.DataFrame(bursts[:30])
            fig_b = px.bar(
                df_b.sort_values("score"),
                x="score", y="entity", orientation="h",
                color="score",
                color_continuous_scale=["#FFF9C4", "#F57F17"],
                text="count",
                labels={"entity": "Сущность", "score": "Burst score", "count": "Упом."},
            )
            fig_b.update_layout(
                coloraxis_showscale=False,
                plot_bgcolor="white", paper_bgcolor="white",
                margin=dict(l=0, r=0, t=0, b=0),
                height=max(350, len(df_b) * 26),
            )
            fig_b.update_traces(texttemplate="×%{text}", textposition="outside")
            st.plotly_chart(fig_b, use_container_width=True)

            with st.expander("Полная таблица"):
                st.dataframe(pd.DataFrame(bursts), use_container_width=True, hide_index=True)

# ─── Вкладка 4: Hotness ─────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="tab-desc">Hotness = w₁·Novelty + w₂·Burst + w₃·Credibility + w₄·Breadth + w₅·Materiality</div>', unsafe_allow_html=True)

    with st.expander("Легенда формулы", expanded=False):
        st.markdown("""
| Компонент | Вес | Описание |
|---|---|---|
| **Novelty** | 0.25 | Новизна — насколько новость отличается от предыдущих в графе (по dd-рёбрам: чем меньше связей с похожими, тем выше) |
| **Burst** | 0.30 | Всплеск — Z-score упоминаний главной сущности новости в сравнении с историческим фоном |
| **Credibility** | 0.20 | Доверие к источнику — нормированный PageRank канала-источника в графе сущностей |
| **Breadth** | 0.15 | Охват — количество уникальных сущностей в новости (нормировано по максимуму в выборке) |
| **Materiality** | 0.10 | Существенность — доля именованных сущностей финансовых тематик (ORG, тикеры) среди всех сущностей |

Итоговый **Hotness ∈ [0, 1]** — взвешенная сумма, все компоненты нормированы на [0, 1].
""")

    hot_limit = st.slider("Новостей для расчёта", 10, 100, 20, step=10)

    if st.button("Рассчитать Hotness", type="primary"):
        with st.spinner("Вычисляем…"):
            from analysis.hotness import compute_hotness_batch
            sample_h = load_news(hot_limit)
            scores = compute_hotness_batch(sample_h, G)

        items = []
        news_by_id = {n.id: n for n in sample_h}
        for nid, (score, comp) in sorted(scores.items(), key=lambda x: -x[1][0]):
            n = news_by_id.get(nid)
            if n:
                items.append({
                    "ID": nid,
                    "Источник": n.source,
                    "Заголовок": (n.title or n.text[:60])[:60],
                    "Hotness": round(score, 4),
                    "Novelty": round(comp.get("novelty", 0), 3),
                    "Burst": round(comp.get("burst", 0), 3),
                    "Credibility": round(comp.get("credibility", 0), 3),
                    "Breadth": round(comp.get("breadth", 0), 3),
                    "Materiality": round(comp.get("materiality", 0), 3),
                })

        if items:
            df_h = pd.DataFrame(items)

            # Radar-график для топ новости (все 5 компонентов)
            top_item = items[0]
            categories = ["Novelty", "Burst", "Credibility", "Breadth", "Materiality"]
            values = [top_item[c] for c in categories]
            fig_r = go.Figure(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                fillcolor="rgba(2,119,189,0.15)",
                line=dict(color="#0277BD", width=2),
                name=f"ID {top_item['ID']}",
            ))
            fig_r.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=False,
                title=f"Топ-1: ID {top_item['ID']}",
                height=320,
                margin=dict(l=40, r=40, t=50, b=20),
            )
            col_r, col_t = st.columns([1, 2])
            with col_r:
                st.plotly_chart(fig_r, use_container_width=True)
            with col_t:
                st.dataframe(
                    df_h,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Hotness": st.column_config.ProgressColumn(
                            "Hotness", min_value=0, max_value=1, format="%.3f"
                        ),
                        "Novelty": st.column_config.ProgressColumn(
                            "Novelty", min_value=0, max_value=1, format="%.3f"
                        ),
                        "Burst": st.column_config.ProgressColumn(
                            "Burst", min_value=0, max_value=1, format="%.3f"
                        ),
                        "Credibility": st.column_config.ProgressColumn(
                            "Credibility", min_value=0, max_value=1, format="%.3f"
                        ),
                        "Breadth": st.column_config.ProgressColumn(
                            "Breadth", min_value=0, max_value=1, format="%.3f"
                        ),
                        "Materiality": st.column_config.ProgressColumn(
                            "Materiality", min_value=0, max_value=1, format="%.3f"
                        ),
                    },
                )
