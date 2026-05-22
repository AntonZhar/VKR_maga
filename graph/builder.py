from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from typing import Optional

import networkx as nx
from loguru import logger

from config.settings import settings
from graph.edges import (
    TOP_K,
    THRESHOLDS,
    EdgeType,
    NodeType,
    make_doc_node,
    make_entity_node,
    make_word_node,
)

# Шумовые сущности, которые не должны попадать в граф
_ENTITY_NOISE: frozenset[str] = frozenset({"Ъ", "ЪЪ", "РБК", "ТАСС"})

# ── doc-word (TF-IDF) ─────────────────────────────────────────────────────────

def _build_dw_edges(G: nx.Graph, docs: list[dict]) -> None:
    """
    Добавляет рёбра doc–word с весом TF-IDF.
    docs — список {'id': int, 'tokens': list[str]}
    """
    threshold = settings.graph_threshold_dw
    N = len(docs)
    if N == 0:
        return

    # df[term] = кол-во документов, содержащих term
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc["tokens"]))

    for doc in docs:
        doc_node = make_doc_node(doc["id"])
        tokens = doc["tokens"]
        if not tokens:
            continue

        tf: Counter[str] = Counter(tokens)
        total = len(tokens)

        for term, count in tf.items():
            tf_val = count / total
            idf_val = math.log((N + 1) / (df[term] + 1)) + 1  # сглаженный IDF
            tfidf = tf_val * idf_val

            if tfidf < threshold:
                continue

            word_node = make_word_node(term)
            if not G.has_node(word_node):
                G.add_node(word_node, type=NodeType.WORD, label=term)
            G.add_edge(doc_node, word_node, etype=EdgeType.DW, weight=round(tfidf, 6))


# ── word-word (PMI) ───────────────────────────────────────────────────────────

def _build_ww_edges(G: nx.Graph, docs: list[dict]) -> None:
    """
    Добавляет рёбра word–word с весом PMI (скользящее окно 5).
    Для каждого слова оставляет только Top-K соседей.
    """
    threshold = settings.graph_threshold_ww
    top_k = settings.graph_top_k_ww
    window = 5

    co_count: Counter[tuple[str, str]] = Counter()
    term_count: Counter[str] = Counter()
    total_windows = 0

    for doc in docs:
        tokens = doc["tokens"]
        for i, t in enumerate(tokens):
            term_count[t] += 1
            window_tokens = tokens[i + 1: i + window + 1]
            for t2 in window_tokens:
                pair = (min(t, t2), max(t, t2))
                co_count[pair] += 1
                total_windows += 1

    if total_windows == 0:
        return

    # PMI = log2(P(t1,t2) / (P(t1) * P(t2)))
    total_terms = sum(term_count.values()) or 1

    # Агрегируем кандидатов по каждому слову
    candidates: dict[str, list[tuple[float, str]]] = defaultdict(list)

    for (t1, t2), co in co_count.items():
        p_t1 = term_count[t1] / total_terms
        p_t2 = term_count[t2] / total_terms
        p_co = co / total_windows
        if p_t1 <= 0 or p_t2 <= 0:
            continue
        pmi = math.log2(p_co / (p_t1 * p_t2) + 1e-10)
        if pmi < threshold:
            continue
        candidates[t1].append((pmi, t2))
        candidates[t2].append((pmi, t1))

    # Для каждого слова — только top_k соседей
    added: set[tuple[str, str]] = set()
    for term, neighbours in candidates.items():
        top = sorted(neighbours, key=lambda x: x[0], reverse=True)[:top_k]
        w1 = make_word_node(term)
        for pmi, neighbour in top:
            w2 = make_word_node(neighbour)
            key = (min(w1, w2), max(w1, w2))
            if key in added:
                continue
            added.add(key)
            for node in (w1, w2):
                if not G.has_node(node):
                    lbl = node.replace("word_", "")
                    G.add_node(node, type=NodeType.WORD, label=lbl)
            G.add_edge(w1, w2, etype=EdgeType.WW, weight=round(pmi, 6))


# ── doc-doc (cosine similarity) ───────────────────────────────────────────────

def _build_dd_edges(G: nx.Graph, docs: list[dict]) -> None:
    """
    Добавляет рёбра doc–doc с весом cosine similarity (TF-IDF векторы).
    Для каждого документа — только Top-K похожих.
    """
    if len(docs) < 2:
        return

    threshold = settings.graph_threshold_dd
    top_k = settings.graph_top_k_dd

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
    except ImportError:
        logger.warning("scikit-learn not installed, skipping dd edges")
        return

    texts = [" ".join(doc["tokens"]) for doc in docs]
    ids = [doc["id"] for doc in docs]

    # Пустые документы заменяем заглушкой
    texts = [t if t.strip() else "пустой" for t in texts]

    vectorizer = TfidfVectorizer(max_features=10_000, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)

    # Батчами, чтобы не ломать память при большом N
    batch_size = 500
    n = len(docs)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = matrix[start:end]
        sims = cosine_similarity(batch, matrix)  # (batch_size, n)

        for i, row in enumerate(sims):
            doc_idx = start + i
            doc_node = make_doc_node(ids[doc_idx])

            # Убираем self-similarity
            row[doc_idx] = 0.0
            # Берём top_k индексов выше порога
            top_indices = np.argsort(row)[::-1][:top_k * 2]

            added = 0
            for j in top_indices:
                if row[j] < threshold:
                    break
                if j == doc_idx:
                    continue
                other_node = make_doc_node(ids[j])
                key = (min(doc_node, other_node), max(doc_node, other_node))
                if not G.has_edge(*key):
                    G.add_edge(doc_node, other_node, etype=EdgeType.DD, weight=round(float(row[j]), 6))
                    added += 1
                if added >= top_k:
                    break


# ── doc-entity (частота упоминания) ──────────────────────────────────────────

def _build_de_edges(G: nx.Graph, docs: list[dict]) -> None:
    """Добавляет рёбра doc–entity."""
    for doc in docs:
        doc_node = make_doc_node(doc["id"])
        entities = doc.get("entities", {})

        for ent_type, ent_list in [
            ("PER", entities.get("persons", [])),
            ("ORG", entities.get("orgs", [])),
            ("LOC", entities.get("locations", [])),
        ]:
            for ent in ent_list:
                normal = ent.get("normal") or ent.get("text", "")
                if not normal:
                    continue
                if len(normal.strip()) < 2 or normal.strip().upper() in _ENTITY_NOISE:
                    continue
                ent_node = make_entity_node(normal, ent_type)
                if not G.has_node(ent_node):
                    G.add_node(
                        ent_node,
                        type=NodeType.ENTITY,
                        label=normal,
                        ent_type=ent_type,
                    )
                if G.has_edge(doc_node, ent_node):
                    G[doc_node][ent_node]["weight"] += 1
                else:
                    G.add_edge(doc_node, ent_node, etype=EdgeType.DE, weight=1)

        # Тикеры
        for ticker in entities.get("tickers", []):
            ent_node = make_entity_node(ticker, "TICKER")
            if not G.has_node(ent_node):
                G.add_node(ent_node, type=NodeType.ENTITY, label=ticker, ent_type="TICKER")
            if G.has_edge(doc_node, ent_node):
                G[doc_node][ent_node]["weight"] += 1
            else:
                G.add_edge(doc_node, ent_node, etype=EdgeType.DE, weight=1)


# ── entity-entity (общие документы) ──────────────────────────────────────────

def _build_ee_edges(G: nx.Graph, docs: list[dict]) -> None:
    """
    Два entity связываются если встречаются в одном документе.
    Вес = кол-во общих документов.
    """
    ent_to_docs: dict[str, set[int]] = defaultdict(set)

    for doc in docs:
        entities = doc.get("entities", {})
        doc_id = doc["id"]
        all_ents = []
        for ent_type, ent_list in [
            ("PER", entities.get("persons", [])),
            ("ORG", entities.get("orgs", [])),
            ("LOC", entities.get("locations", [])),
        ]:
            for ent in ent_list:
                normal = ent.get("normal") or ent.get("text", "")
                if not normal:
                    continue
                if len(normal.strip()) < 2 or normal.strip().upper() in _ENTITY_NOISE:
                    continue
                all_ents.append(make_entity_node(normal, ent_type))

        for ticker in entities.get("tickers", []):
            all_ents.append(make_entity_node(ticker, "TICKER"))

        for ent_node in all_ents:
            ent_to_docs[ent_node].add(doc_id)

    ent_list_all = list(ent_to_docs.keys())
    for i in range(len(ent_list_all)):
        for j in range(i + 1, len(ent_list_all)):
            e1, e2 = ent_list_all[i], ent_list_all[j]
            common = len(ent_to_docs[e1] & ent_to_docs[e2])
            if common > 0:
                G.add_edge(e1, e2, etype=EdgeType.EE, weight=common)


# ── Главная функция ───────────────────────────────────────────────────────────

def build_graph(news_list: list) -> nx.Graph:
    """
    Строит гетерогенный граф G = (V, E, φ, ψ, w).

    news_list — список SQLAlchemy News объектов (или dict).
    """
    logger.info(f"Building graph from {len(news_list)} news items...")

    G = nx.Graph()

    # Преобразуем ORM-объекты в plain dict
    docs: list[dict] = []
    for news in news_list:
        if hasattr(news, "__dict__"):
            nid = news.id
            tokens_raw = news.tokens_json or "[]"
            entities_raw = news.entities_json or "{}"
            source = news.source
        else:
            nid = news["id"]
            tokens_raw = news.get("tokens_json", "[]")
            entities_raw = news.get("entities_json", "{}")
            source = news.get("source", "")

        try:
            tokens = json.loads(tokens_raw) if isinstance(tokens_raw, str) else tokens_raw
        except json.JSONDecodeError:
            tokens = []

        try:
            entities = json.loads(entities_raw) if isinstance(entities_raw, str) else entities_raw
        except json.JSONDecodeError:
            entities = {}

        docs.append({
            "id": nid,
            "tokens": tokens or [],
            "entities": entities or {},
            "source": source,
        })

        doc_node = make_doc_node(nid)
        G.add_node(doc_node, type=NodeType.DOC, news_id=nid, source=source)

    # Добавляем рёбра в порядке из ТЗ
    logger.info("  Building doc-word edges (TF-IDF)...")
    _build_dw_edges(G, docs)

    logger.info("  Building word-word edges (PMI)...")
    _build_ww_edges(G, docs)

    logger.info("  Building doc-doc edges (cosine)...")
    _build_dd_edges(G, docs)

    logger.info("  Building doc-entity edges...")
    _build_de_edges(G, docs)

    logger.info("  Building entity-entity edges...")
    _build_ee_edges(G, docs)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    logger.success(f"Graph built: {n_nodes} nodes, {n_edges} edges")

    return G


# ── Подграфы для аналитики ────────────────────────────────────────────────────

def build_word_subgraph(G: nx.Graph, news_id: Optional[int] = None) -> nx.Graph:
    """
    Возвращает подграф из word-узлов и ww-рёбер.
    Если news_id указан — только слова этого документа.
    """
    if news_id is not None:
        doc_node = make_doc_node(news_id)
        # Слова, связанные с данным документом через dw
        word_nodes = {
            v for u, v, d in G.edges(doc_node, data=True)
            if d.get("etype") == EdgeType.DW
        }
        # Подграф: только эти слова + ww-рёбра между ними
        subgraph_nodes = word_nodes
        sub = G.subgraph(subgraph_nodes).copy()
        # Оставляем только ww-рёбра
        edges_to_remove = [
            (u, v) for u, v, d in sub.edges(data=True) if d.get("etype") != EdgeType.WW
        ]
        sub.remove_edges_from(edges_to_remove)
        # Добавляем изолированные слова (без ww-рёбер тоже нужны для PageRank)
        for wn in word_nodes:
            if not sub.has_node(wn):
                sub.add_node(wn, **G.nodes[wn])
        return sub

    # Глобальный word subgraph
    word_nodes = {n for n, d in G.nodes(data=True) if d.get("type") == NodeType.WORD}
    sub = G.subgraph(word_nodes).copy()
    edges_to_remove = [
        (u, v) for u, v, d in sub.edges(data=True) if d.get("etype") != EdgeType.WW
    ]
    sub.remove_edges_from(edges_to_remove)
    return sub


def build_sentence_subgraph(sentences: list[str]) -> nx.Graph:
    """
    Строит граф предложений для LexRank.
    Узлы = предложения, рёбра = cosine similarity (TF-IDF).
    """
    if len(sentences) < 2:
        G = nx.Graph()
        for i, s in enumerate(sentences):
            G.add_node(i, text=s)
        return G

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        G = nx.Graph()
        for i, s in enumerate(sentences):
            G.add_node(i, text=s)
        return G

    vectorizer = TfidfVectorizer(min_df=1)
    matrix = vectorizer.fit_transform(sentences)
    sims = cosine_similarity(matrix)

    G = nx.Graph()
    for i, s in enumerate(sentences):
        G.add_node(i, text=s)

    threshold = 0.1
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            w = float(sims[i, j])
            if w >= threshold:
                G.add_edge(i, j, weight=w)

    return G


def build_doc_subgraph(G: nx.Graph) -> nx.Graph:
    """Возвращает подграф только из doc-узлов и dd-рёбер."""
    doc_nodes = {n for n, d in G.nodes(data=True) if d.get("type") == NodeType.DOC}
    sub = G.subgraph(doc_nodes).copy()
    edges_to_remove = [
        (u, v) for u, v, d in sub.edges(data=True) if d.get("etype") != EdgeType.DD
    ]
    sub.remove_edges_from(edges_to_remove)
    return sub
