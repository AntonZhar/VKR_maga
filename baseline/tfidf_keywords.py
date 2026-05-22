"""
Baseline: извлечение ключевых слов через TF-IDF без графа.

Сравнивается с: analysis/keywords.py (PageRank + TF-IDF на word-подграфе).
"""
from __future__ import annotations

import math
from collections import Counter

from preprocessing.normalizer import tokenize, clean_text


def _get_tokens(text: str) -> list[str]:
    """Tokenize via normalizer (без pymorphy2)."""
    return tokenize(clean_text(text))


def extract_keywords_tfidf(
    target_text: str,
    corpus: list[str],
    top_k: int = 10,
) -> list[dict]:
    """
    Извлекает ключевые слова документа через классический TF-IDF.

    Алгоритм:
        TF(t, d)  = count(t, d) / len(d)
        IDF(t)    = log( N / (1 + df(t)) ) + 1
        score(t)  = TF * IDF
    Возвращает top_k слов по убыванию TF-IDF score.

    Args:
        target_text: текст целевой новости
        corpus: список текстов всего корпуса (для IDF)
        top_k: число ключевых слов

    Returns:
        [{'word': 'сбербанк', 'score': 0.234}, ...]
    """
    target_tokens = _get_tokens(target_text)
    if not target_tokens:
        return []

    corpus_tokens: list[list[str]] = [_get_tokens(t) for t in corpus]
    all_docs = corpus_tokens + [target_tokens]
    N = len(all_docs)

    # IDF по всему корпусу
    df: Counter[str] = Counter()
    for doc in all_docs:
        for word in set(doc):
            df[word] += 1

    # TF для целевого документа
    tf: Counter[str] = Counter(target_tokens)
    doc_len = len(target_tokens)

    scores: dict[str, float] = {}
    for word, count in tf.items():
        term_tf = count / doc_len
        term_idf = math.log(N / (1 + df[word])) + 1
        scores[word] = round(term_tf * term_idf, 6)

    top = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [{"word": w, "score": s} for w, s in top]


def extract_keywords_tfidf_batch(
    news_list: list,
    top_k: int = 10,
) -> dict[int, list[dict]]:
    """
    Пакетное извлечение ключевых слов для списка новостей.

    Args:
        news_list: список ORM-объектов News или dict с полями id, text
        top_k: число ключевых слов

    Returns:
        {news_id: [{'word': ..., 'score': ...}, ...]}
    """
    def get_text(n) -> str:
        return getattr(n, "text", None) or n.get("text", "") or ""

    def get_id(n) -> int:
        return getattr(n, "id", None) or n.get("id", 0)

    corpus = [get_text(n) for n in news_list]

    result: dict[int, list[dict]] = {}
    for i, news in enumerate(news_list):
        other = corpus[:i] + corpus[i + 1:]
        keywords = extract_keywords_tfidf(get_text(news), other, top_k=top_k)
        result[get_id(news)] = keywords

    return result
