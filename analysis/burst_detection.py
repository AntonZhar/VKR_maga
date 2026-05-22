from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from loguru import logger


def _get_reference_time(news_list: list) -> datetime:
    """Возвращает максимальный published_at из списка новостей (или utcnow если список пустой)."""
    import json
    best = None
    for news in news_list:
        pub = news.published_at if hasattr(news, "published_at") else news.get("published_at")
        if pub is None:
            continue
        if pub.tzinfo is not None:
            pub = pub.replace(tzinfo=None)
        if best is None or pub > best:
            best = pub
    return best if best is not None else datetime.utcnow()


def compute_burst_score(
    entity: str,
    news_list: list,
    window_hours: int = 24,
    history_days: int = 7,
) -> float:
    import json

    now = _get_reference_time(news_list)
    window_start = now - timedelta(hours=window_hours)
    history_start = now - timedelta(days=history_days)

    # Подсчёт упоминаний по дням за историю
    daily_counts: Counter[str] = Counter()
    current_count = 0

    entity_lower = entity.lower()

    for news in news_list:
        if hasattr(news, "entities_json"):
            ent_raw = news.entities_json or "{}"
            pub = news.published_at
        else:
            ent_raw = news.get("entities_json", "{}")
            pub = news.get("published_at", now)

        if pub is None:
            continue
        if pub.tzinfo is not None:
            pub = pub.replace(tzinfo=None)
        if pub < history_start:
            continue

        try:
            entities = json.loads(ent_raw) if isinstance(ent_raw, str) else ent_raw
        except Exception:
            continue

        # Проверяем все типы сущностей
        all_mentions: list[str] = []
        for key in ("persons", "orgs", "locations"):
            for ent in entities.get(key, []):
                normal = ent.get("normal") or ent.get("text", "")
                all_mentions.append(normal.lower())
        for ticker in entities.get("tickers", []):
            all_mentions.append(ticker.lower())

        if entity_lower not in all_mentions:
            continue

        if pub >= window_start:
            current_count += 1
        else:
            day_key = pub.strftime("%Y-%m-%d")
            daily_counts[day_key] += 1

    n_days = max(1, int((window_start - history_start).total_seconds() / 86400))
    counts = [
        daily_counts.get(
            (history_start + timedelta(days=i)).strftime("%Y-%m-%d"), 0
        )
        for i in range(n_days)
    ]

    n = len(counts)
    mean = sum(counts) / n
    variance = sum((c - mean) ** 2 for c in counts) / n
    std = math.sqrt(variance)

    min_std = max(std, 1.0)
    z = (current_count - mean) / min_std
    return _sigmoid(z)


def _sigmoid(z: float) -> float:
    """Нормализует Z-score в (0, 1)."""
    z = max(-500.0, min(500.0, z))
    return round(1 / (1 + math.exp(-z)), 6)


def detect_bursts(
    news_list: list,
    threshold: float = 2.0,
    window_hours: int = 24,
) -> list[dict]:
    import json

    now = _get_reference_time(news_list)
    window_start = now - timedelta(hours=window_hours)

    # Собираем все уникальные сущности из текущего окна
    entity_counts: Counter[str] = Counter()

    for news in news_list:
        if hasattr(news, "entities_json"):
            ent_raw = news.entities_json or "{}"
            pub = news.published_at
        else:
            ent_raw = news.get("entities_json", "{}")
            pub = news.get("published_at", now)

        if pub is None:
            continue
        if pub.tzinfo is not None:
            pub = pub.replace(tzinfo=None)
        if pub < window_start:
            continue

        try:
            entities = json.loads(ent_raw) if isinstance(ent_raw, str) else ent_raw
        except Exception:
            continue

        for key in ("persons", "orgs", "locations"):
            for ent in entities.get(key, []):
                normal = ent.get("normal") or ent.get("text", "")
                if normal:
                    entity_counts[normal] += 1
        for ticker in entities.get("tickers", []):
            entity_counts[ticker] += 1

    results = []
    for entity, count in entity_counts.most_common(100):
        score = compute_burst_score(entity, news_list, window_hours=window_hours)
        if score >= _sigmoid(threshold):
            results.append({
                "entity": entity,
                "score": score,
                "count": count,
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"Bursts detected: {len(results)} entities above threshold={threshold}")
    return results
