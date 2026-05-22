from __future__ import annotations

import json

import networkx as nx

from config.settings import settings

WEIGHTS = {
    "novelty":     settings.hotness_w1,   # 0.25
    "burst":       settings.hotness_w2,   # 0.30
    "credibility": settings.hotness_w3,   # 0.20
    "breadth":     settings.hotness_w4,   # 0.15
    "materiality": settings.hotness_w5,   # 0.10
}

MAX_ENTITIES = 20


def _get_entities(news) -> dict:
    """Безопасно извлекает entities_json как dict."""
    raw = getattr(news, "entities_json", None) or "{}"
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return {}
    return raw or {}


def _has_ticker(news) -> bool:
    """Проверяет наличие тикера MOEX в новости."""
    ents = _get_entities(news)
    return len(ents.get("tickers", [])) > 0


def _count_unique_entities(news) -> int:
    """Подсчитывает кол-во уникальных сущностей всех типов."""
    ents = _get_entities(news)
    unique: set[str] = set()
    for key in ("persons", "orgs", "locations"):
        for e in ents.get(key, []):
            normal = e.get("normal") or e.get("text", "")
            if normal:
                unique.add(normal)
    for t in ents.get("tickers", []):
        unique.add(t)
    return len(unique)


def _get_main_entity(news) -> str:
    """Возвращает главную сущность новости (первый тикер, затем первый ORG)."""
    ents = _get_entities(news)
    tickers = ents.get("tickers", [])
    if tickers:
        return tickers[0]
    orgs = ents.get("orgs", [])
    if orgs:
        return orgs[0].get("normal") or orgs[0].get("text", "")
    persons = ents.get("persons", [])
    if persons:
        return persons[0].get("normal") or persons[0].get("text", "")
    return ""


def compute_novelty(news, existing_news: list, G: nx.Graph | None = None) -> float:
    if not existing_news:
        return 1.0

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        current_text = getattr(news, "text", "") or ""
        corpus = [getattr(n, "text", "") or "" for n in existing_news[-50:]]

        if not current_text.strip():
            return 0.5

        vectorizer = TfidfVectorizer(max_features=5_000, sublinear_tf=True)
        matrix = vectorizer.fit_transform([current_text] + corpus)
        sims = cosine_similarity(matrix[0:1], matrix[1:])
        max_sim = float(sims.max())
        return round(1.0 - max_sim, 6)
    except Exception:
        return 0.5


def compute_hotness(
    news,
    G: nx.Graph,
    existing_news: list | None = None,
    precomputed_burst: float | None = None,
) -> tuple[float, dict]:
    if existing_news is None:
        existing_news = []

    # N — Novelty: насколько новость отличается от предыдущих
    novelty = compute_novelty(news, existing_news, G)

    # B — Burst: всплеск упоминаний главной сущности
    if precomputed_burst is not None:
        burst = precomputed_burst
    else:
        from analysis.burst_detection import compute_burst_score
        main_entity = _get_main_entity(news)
        burst = compute_burst_score(main_entity, existing_news) if main_entity else 0.3

    # C — Credibility: доверие к источнику
    credibility = getattr(news, "credibility", 0.5)
    if credibility is None:
        credibility = 0.5

    # Br — Breadth: разнообразие охвата (нормализованное кол-во сущностей)
    n_ents = _count_unique_entities(news)
    breadth = min(n_ents / MAX_ENTITIES, 1.0)

    # M — Materiality: наличие тикера MOEX = финансовая значимость
    materiality = 1.0 if _has_ticker(news) else 0.3

    components = {
        "novelty":     round(novelty, 4),
        "burst":       round(burst, 4),
        "credibility": round(credibility, 4),
        "breadth":     round(breadth, 4),
        "materiality": round(materiality, 4),
    }

    hotness = sum(WEIGHTS[k] * v for k, v in components.items())
    hotness = round(min(max(hotness, 0.0), 1.0), 6)

    return hotness, components


def compute_hotness_batch(
    news_list: list,
    G: nx.Graph,
    burst_scores: dict[str, float] | None = None,
) -> dict[int, tuple[float, dict]]:
    result: dict[int, tuple[float, dict]] = {}

    for i, news in enumerate(news_list):
        nid = getattr(news, "id", None) or news.get("id")
        existing = news_list[:i]   # новости до текущей

        main_entity = _get_main_entity(news)
        if burst_scores and main_entity and main_entity in burst_scores:
            burst = burst_scores[main_entity]
        else:
            burst = None

        hotness, components = compute_hotness(news, G, existing, precomputed_burst=burst)
        result[nid] = (hotness, components)

    return result
