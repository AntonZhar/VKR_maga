from __future__ import annotations

import re
from datetime import datetime
from typing import Optional

from config.settings import settings

# ── Константы ─────────────────────────────────────────────────────────────────

MIN_TEXT_LENGTH = 50

# Токены, характерные для рекламы и нерелевантного контента
SPAM_TOKENS: frozenset[str] = frozenset({
    "реклама", "рекламное", "промокод", "promo", "скидка", "скидки",
    "розыгрыш", "конкурс", "выиграй", "выигрыш", "бесплатно", "халява",
    "подпишись", "подписывайся", "жми", "кликай", "переходи по ссылке",
    "купи сейчас", "заказать здесь", "партнёрская ссылка", "партнерская ссылка",
    "18+", "казино", "букмекер", "ставки на спорт", "слот", "слоты",
    "nft", "airdrop", "форекс", "forex", "памп",
    "пассивный доход", "гарантированный доход", "инвестируй от",
})

# Эмодзи, типичные для рекламных постов
_RE_SPAM_EMOJI = re.compile(r"[🎁🎰🎲🤑🎉🎊🏆🥇💸🔑🛒🛍️]")


# ── Публичные функции ─────────────────────────────────────────────────────────

def should_skip(
    text: str,
    published_at: datetime,
    max_age_days: Optional[int] = None,
) -> tuple[bool, str]:
    """
    Hard-фильтр новости перед записью в БД.

    Возвращает (True, причина) если новость нужно ПРОПУСТИТЬ,
    или (False, '') если новость валидна.
    """
    if not text:
        return True, "empty_text"

    stripped = text.strip()
    if len(stripped) < MIN_TEXT_LENGTH:
        return True, f"too_short ({len(stripped)} chars)"

    if max_age_days is None:
        max_age_days = settings.parser_backfill_days

    # Нормализуем timezone
    if published_at.tzinfo is not None:
        published_at = published_at.replace(tzinfo=None)

    age_days = (datetime.utcnow() - published_at).days
    if age_days > max_age_days:
        return True, f"too_old ({age_days} days)"

    text_lower = stripped.lower()
    for token in SPAM_TOKENS:
        if token in text_lower:
            return True, f"spam_token: {token!r}"

    if _RE_SPAM_EMOJI.search(stripped):
        return True, "spam_emoji"

    return False, ""


def is_duplicate(
    text: str,
    recent_texts: list[str],
    threshold: Optional[float] = None,
) -> bool:
    """
    Проверяет косинусное сходство текста с последними N новостями (TF-IDF).

    Возвращает True если текст слишком похож на один из recent_texts.
    """
    if not recent_texts or not text:
        return False

    if threshold is None:
        threshold = settings.antispam_threshold

    corpus = recent_texts[-50:]  # последние 50 новостей

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(min_df=1, max_features=5000, sublinear_tf=True)
        matrix = vectorizer.fit_transform([text] + corpus)
        sims = cosine_similarity(matrix[0:1], matrix[1:])
        return float(sims.max()) >= threshold
    except Exception:
        # Если sklearn не работает — пропускаем проверку
        return False
