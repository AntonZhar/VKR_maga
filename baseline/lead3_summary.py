"""
Baseline: Lead-3 суммаризация — первые N предложений текста.

Сравнивается с: analysis/summarizer.py (LexRank через PageRank на графе предложений).

Lead-3 — классический baseline в задачах суммаризации новостей.
Работает на предположении, что журналисты излагают главное в начале.
"""
from __future__ import annotations

from preprocessing.normalizer import split_sentences


def summarize_lead(text: str, n_sentences: int = 3) -> str:
    """
    Извлекательная суммаризация: первые n предложений текста.

    Args:
        text: исходный текст новости
        n_sentences: количество предложений

    Returns:
        строка из первых n_sentences предложений
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""
    selected = sentences[:n_sentences]
    return " ".join(selected)


def summarize_lead_batch(
    news_list: list,
    n_sentences: int = 3,
) -> dict[int, str]:
    """
    Пакетная Lead-N суммаризация.

    Args:
        news_list: список ORM-объектов News или dict с полями id, text
        n_sentences: число предложений

    Returns:
        {news_id: summary_string}
    """
    def get_text(n) -> str:
        return getattr(n, "text", None) or n.get("text", "") or ""

    def get_id(n) -> int:
        return getattr(n, "id", None) or n.get("id", 0)

    return {
        get_id(news): summarize_lead(get_text(news), n_sentences=n_sentences)
        for news in news_list
    }
