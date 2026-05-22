from __future__ import annotations

import networkx as nx

from config.settings import settings
from graph.builder import build_sentence_subgraph
from preprocessing.normalizer import split_sentences


def summarize(text: str, n_sentences: int = 3) -> str:
    sentences = split_sentences(text)

    if len(sentences) <= n_sentences:
        return " ".join(sentences)

    G = build_sentence_subgraph(sentences)

    if G.number_of_edges() == 0:
        return " ".join(sentences[:n_sentences])

    try:
        scores = nx.pagerank(
            G,
            alpha=settings.pagerank_alpha,
            max_iter=settings.pagerank_max_iter,
            weight="weight",
        )
    except nx.PowerIterationFailedConvergence:
        scores = nx.pagerank(G, alpha=0.85, max_iter=500, weight="weight")

    top_indices = sorted(scores, key=scores.get, reverse=True)[:n_sentences]

    selected = sorted(top_indices)
    return " ".join(sentences[i] for i in selected)


def summarize_batch(
    texts: list[str],
    n_sentences: int = 3,
) -> list[str]:
    """Пакетная суммаризация списка текстов."""
    return [summarize(t, n_sentences=n_sentences) for t in texts]
