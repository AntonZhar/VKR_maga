from __future__ import annotations

import networkx as nx
from loguru import logger

from config.settings import settings
from graph.edges import EdgeType, NodeType, make_doc_node, make_word_node


def extract_keywords(
    G: nx.Graph,
    news_id: int,
    top_k: int = 10,
) -> list[dict]:
    alpha = settings.pagerank_alpha
    max_iter = settings.pagerank_max_iter

    doc_node = make_doc_node(news_id)
    if not G.has_node(doc_node):
        logger.warning(f"Doc node not found: {doc_node}")
        return []

    word_nodes: set[str] = set()
    dw_weights: dict[str, float] = {}

    for _, v, data in G.edges(doc_node, data=True):
        if data.get("etype") == EdgeType.DW:
            word_nodes.add(v)
            dw_weights[v] = data.get("weight", 0.0)

    if not word_nodes:
        return []

    sub = nx.Graph()
    for wn in word_nodes:
        label = G.nodes[wn].get("label", wn.replace("word_", ""))
        sub.add_node(wn, label=label, tfidf=dw_weights.get(wn, 0.0))

    for wn in word_nodes:
        for nbr, edge_data in G[wn].items():
            if nbr in word_nodes and edge_data.get("etype") == EdgeType.WW:
                w = edge_data.get("weight", 0.0)
                if not sub.has_edge(wn, nbr):
                    sub.add_edge(wn, nbr, weight=w)

    if sub.number_of_nodes() == 0:
        return []

    for node in list(nx.isolates(sub)):
        sub.add_edge(node, node, weight=1e-6)

    try:
        max_tfidf = max(dw_weights.values()) or 1.0
        personalization = {
            wn: dw_weights.get(wn, 0.0) / max_tfidf
            for wn in sub.nodes()
        }
        total_pers = sum(personalization.values())
        if total_pers > 0:
            personalization = {k: v / total_pers for k, v in personalization.items()}
        else:
            personalization = None

        scores = nx.pagerank(
            sub,
            alpha=alpha,
            max_iter=max_iter,
            weight="weight",
            personalization=personalization,
        )
    except nx.PowerIterationFailedConvergence:
        scores = nx.pagerank(sub, alpha=alpha, max_iter=max_iter * 5, weight="weight")

    max_score = max(scores.values()) if scores else 1.0
    results = []
    for node, score in scores.items():
        label = sub.nodes[node].get("label", node.replace("word_", ""))
        results.append({"word": label, "score": round(score / max_score, 6)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def extract_keywords_for_all(
    G: nx.Graph,
    news_ids: list[int],
    top_k: int = 10,
) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = {}
    for nid in news_ids:
        result[nid] = extract_keywords(G, nid, top_k=top_k)
    return result
