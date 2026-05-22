"""
Evaluator: сравнительная оценка baseline vs graph-методов.

Метрики:
  - Суммаризация:  ROUGE-1, ROUGE-2, ROUGE-L  (по эталонным summary из annotations/)
  - Ключевые слова: Precision@K, Jaccard overlap между методами
  - Кластеризация: Silhouette score, Davies-Bouldin index, Inertia (для K-Means)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from loguru import logger

ANNOTATIONS_PATH = Path(__file__).parent.parent / "data" / "annotations" / "reference_summaries.json"


# ─── ROUGE ────────────────────────────────────────────────────────────────────

def _ngrams(tokens: list[str], n: int) -> set[tuple]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def rouge_n(hypothesis: str, reference: str, n: int) -> dict[str, float]:
    """
    Вычисляет ROUGE-N (precision, recall, F1) для одной пары текстов.

    Args:
        hypothesis: сгенерированное саммари
        reference: эталонное саммари
        n: размер n-граммы (1 или 2)

    Returns:
        {'precision': ..., 'recall': ..., 'f1': ...}
    """
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = reference.lower().split()

    hyp_ngrams = _ngrams(hyp_tokens, n)
    ref_ngrams = _ngrams(ref_tokens, n)

    overlap = len(hyp_ngrams & ref_ngrams)

    precision = overlap / len(hyp_ngrams) if hyp_ngrams else 0.0
    recall    = overlap / len(ref_ngrams) if ref_ngrams else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def rouge_l(hypothesis: str, reference: str) -> dict[str, float]:
    """
    Вычисляет ROUGE-L (LCS-based F1).
    """
    hyp_tokens = hypothesis.lower().split()
    ref_tokens = reference.lower().split()

    lcs_len = _lcs_length(hyp_tokens, ref_tokens)

    precision = lcs_len / len(hyp_tokens) if hyp_tokens else 0.0
    recall    = lcs_len / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Длина наибольшей общей подпоследовательности (LCS)."""
    m, n = len(a), len(b)
    # Экономия памяти: две строки DP
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def evaluate_summaries(
    generated: dict[int, str],
    annotations_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """
    Оценивает качество саммари по эталонным аннотациям.

    Args:
        generated: {news_id: summary_string}
        annotations_path: путь к JSON-файлу с эталонами

    Returns:
        {
            'rouge1': {'precision': ..., 'recall': ..., 'f1': ...},
            'rouge2': {...},
            'rougeL': {...},
        }
        (усреднённые по всем аннотированным новостям)
    """
    path = annotations_path or ANNOTATIONS_PATH
    if not path.exists():
        logger.warning(f"Annotations file not found: {path}")
        return {}

    with open(path, encoding="utf-8") as f:
        annotations: list[dict] = json.load(f)

    r1_scores, r2_scores, rl_scores = [], [], []

    matched = 0
    for ann in annotations:
        nid = ann["news_id"]
        reference = ann.get("reference_summary", "").strip()
        if not reference or nid not in generated:
            continue

        hyp = generated[nid]
        r1_scores.append(rouge_n(hyp, reference, n=1)["f1"])
        r2_scores.append(rouge_n(hyp, reference, n=2)["f1"])
        rl_scores.append(rouge_l(hyp, reference)["f1"])
        matched += 1

    if matched == 0:
        logger.warning("No matching annotations found.")
        return {}

    logger.info(f"ROUGE evaluated on {matched} annotated news")
    avg = lambda lst: round(sum(lst) / len(lst), 4)
    return {
        "rouge1": {"f1": avg(r1_scores)},
        "rouge2": {"f1": avg(r2_scores)},
        "rougeL": {"f1": avg(rl_scores)},
        "n_samples": matched,
    }


# ─── Keywords ─────────────────────────────────────────────────────────────────

def precision_at_k(
    predicted: list[str],
    relevant: list[str],
    k: int | None = None,
) -> float:
    """
    Precision@K: доля слов из predicted[:k], которые есть в relevant.

    В контексте ключевых слов — насколько predicted слова значимы
    (в качестве "релевантных" берём NER-сущности новости как прокси).
    """
    if not predicted or not relevant:
        return 0.0
    top = predicted[:k] if k else predicted
    relevant_set = {r.lower() for r in relevant}
    hits = sum(1 for w in top if w.lower() in relevant_set)
    return round(hits / len(top), 4)


def jaccard_keywords(
    kws_a: list[str],
    kws_b: list[str],
) -> float:
    """
    Jaccard similarity между двумя списками ключевых слов.
    Используется для сравнения TF-IDF baseline vs PageRank+TF-IDF.
    """
    a = set(w.lower() for w in kws_a)
    b = set(w.lower() for w in kws_b)
    if not a and not b:
        return 1.0
    return round(len(a & b) / len(a | b), 4)


def evaluate_keywords(
    baseline_kws: dict[int, list[dict]],
    graph_kws: dict[int, list[dict]],
    news_list: list,
) -> dict[str, float]:
    """
    Сравнивает ключевые слова baseline (TF-IDF) vs graph (PageRank+TF-IDF).

    Метрики:
        - avg_jaccard: среднее Jaccard overlap между двумя наборами слов
        - baseline_p_at_k: Precision@K baseline vs NER-сущности (прокси)
        - graph_p_at_k:    Precision@K graph   vs NER-сущности (прокси)

    Args:
        baseline_kws: {news_id: [{'word': ..., 'score': ...}]}
        graph_kws:    {news_id: [{'word': ..., 'score': ...}]}
        news_list:    список новостей с entities_json

    Returns:
        {'avg_jaccard': ..., 'baseline_p_at_k': ..., 'graph_p_at_k': ...}
    """
    import json as _json

    jaccards, base_p, graph_p = [], [], []

    def get_id(n): return getattr(n, "id", None) or n.get("id", 0)
    def get_ents(n):
        raw = getattr(n, "entities_json", None) or n.get("entities_json", "{}")
        try:
            d = _json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            d = {}
        relevant = []
        for key in ("persons", "orgs", "locations"):
            for e in d.get(key, []):
                t = e.get("normal") or e.get("text", "")
                if t:
                    relevant.extend(t.lower().split())
        relevant.extend(t.lower() for t in d.get("tickers", []))
        return relevant

    for news in news_list:
        nid = get_id(news)
        bk = [item["word"] for item in baseline_kws.get(nid, [])]
        gk = [item["word"] for item in graph_kws.get(nid, [])]
        ents = get_ents(news)

        if bk and gk:
            jaccards.append(jaccard_keywords(bk, gk))
        if bk and ents:
            base_p.append(precision_at_k(bk, ents))
        if gk and ents:
            graph_p.append(precision_at_k(gk, ents))

    avg = lambda lst: round(sum(lst) / len(lst), 4) if lst else 0.0
    return {
        "avg_jaccard_overlap": avg(jaccards),
        "baseline_precision_at_k": avg(base_p),
        "graph_precision_at_k": avg(graph_p),
        "n_samples": len(jaccards),
    }


# ─── Clustering ───────────────────────────────────────────────────────────────

def evaluate_clustering(
    labels: dict[int, int],
    news_list: list,
    max_features: int = 5_000,
) -> dict[str, float]:
    """
    Внутренние метрики качества кластеризации (без эталона).

    Метрики:
        - silhouette: [-1, 1], чем выше — тем лучше
        - davies_bouldin: [0, ∞), чем ниже — тем лучше
        - n_clusters: итоговое число кластеров

    Args:
        labels: {news_id: cluster_id}
        news_list: список новостей для построения TF-IDF матрицы

    Returns:
        {'silhouette': ..., 'davies_bouldin': ..., 'n_clusters': ...}
    """
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    from sklearn.feature_extraction.text import TfidfVectorizer

    def get_id(n): return getattr(n, "id", None) or n.get("id", 0)
    def get_text(n): return getattr(n, "text", None) or n.get("text", "") or ""

    # Выравниваем порядок
    ordered = [(get_id(n), get_text(n)) for n in news_list if get_id(n) in labels]
    if len(ordered) < 3:
        return {}

    ids_ordered, texts_ordered = zip(*ordered)
    y = [labels[nid] for nid in ids_ordered]
    n_unique = len(set(y))

    if n_unique < 2:
        return {"n_clusters": n_unique, "silhouette": 0.0, "davies_bouldin": 0.0}

    vectorizer = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=2)
    X = vectorizer.fit_transform(texts_ordered)

    try:
        sil = silhouette_score(X, y, metric="cosine")
    except Exception:
        sil = 0.0

    try:
        db = davies_bouldin_score(X.toarray(), y)
    except Exception:
        db = 0.0

    return {
        "n_clusters": n_unique,
        "silhouette": round(float(sil), 4),
        "davies_bouldin": round(float(db), 4),
    }


# ─── Сводная таблица ──────────────────────────────────────────────────────────

def compare_methods(
    news_list: list,
    graph: object,               # nx.Graph
    n_keywords: int = 10,
    n_sentences: int = 3,
    n_clusters_override: int | None = None,
    annotations_path: Path | None = None,
) -> dict:
    """
    Запускает оба метода (baseline и graph) и возвращает сводную таблицу метрик.

    Returns:
        {
            'keywords':     {'avg_jaccard_overlap': ..., 'baseline_precision_at_k': ..., 'graph_precision_at_k': ...},
            'summarization': {'baseline': {'rouge1': ..., ...}, 'graph': {'rouge1': ..., ...}},
            'clustering':   {'baseline_kmeans': {...}, 'graph_spectral': {...}},
        }
    """
    from database.repository import NewsRepository

    logger.info("=== Baseline comparison started ===")

    # ── Ключевые слова ──
    logger.info("Computing keywords (TF-IDF baseline)…")
    from baseline.tfidf_keywords import extract_keywords_tfidf_batch
    baseline_kws = extract_keywords_tfidf_batch(news_list, top_k=n_keywords)

    logger.info("Computing keywords (Graph PageRank)…")
    from analysis.keywords import extract_keywords
    graph_kws: dict[int, list[dict]] = {}
    for news in news_list:
        nid = getattr(news, "id", None) or news.get("id", 0)
        kws = extract_keywords(graph, nid, top_k=n_keywords)
        if kws:
            graph_kws[nid] = kws

    kw_metrics = evaluate_keywords(baseline_kws, graph_kws, news_list)
    logger.info(f"Keywords metrics: {kw_metrics}")

    # ── Суммаризация ──
    logger.info("Computing summaries (Lead-N baseline)…")
    from baseline.lead3_summary import summarize_lead_batch
    baseline_sums = summarize_lead_batch(news_list, n_sentences=n_sentences)

    logger.info("Computing summaries (LexRank graph)…")
    from analysis.summarizer import summarize
    def get_text(n): return getattr(n, "text", None) or n.get("text", "") or ""
    def get_id(n): return getattr(n, "id", None) or n.get("id", 0)
    graph_sums = {get_id(n): summarize(get_text(n), n_sentences=n_sentences) for n in news_list}

    sum_metrics_baseline = evaluate_summaries(baseline_sums, annotations_path)
    sum_metrics_graph    = evaluate_summaries(graph_sums, annotations_path)
    logger.info(f"Summarization baseline ROUGE: {sum_metrics_baseline}")
    logger.info(f"Summarization graph ROUGE: {sum_metrics_graph}")

    # ── Кластеризация ──
    logger.info("Computing clusters (K-Means baseline)…")
    from baseline.kmeans_clustering import cluster_kmeans
    kmeans_labels = cluster_kmeans(news_list, n_clusters=n_clusters_override)
    kmeans_metrics = evaluate_clustering(kmeans_labels, news_list)

    logger.info("Computing clusters (SpectralClustering graph)…")
    from analysis.clustering import cluster_documents
    def get_ids(lst): return [get_id(n) for n in lst]
    spectral_labels = cluster_documents(graph, news_ids=get_ids(news_list), n_clusters=n_clusters_override)
    spectral_metrics = evaluate_clustering(spectral_labels, news_list)

    logger.info(f"Clustering K-Means: {kmeans_metrics}")
    logger.info(f"Clustering Spectral: {spectral_metrics}")

    return {
        "keywords": kw_metrics,
        "summarization": {
            "baseline_lead": sum_metrics_baseline,
            "graph_lexrank": sum_metrics_graph,
        },
        "clustering": {
            "baseline_kmeans":    kmeans_metrics,
            "graph_spectral":     spectral_metrics,
        },
    }
