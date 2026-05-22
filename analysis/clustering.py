from __future__ import annotations

import numpy as np
import networkx as nx
from loguru import logger

from graph.edges import NodeType, make_doc_node


def _get_adjacency_matrix(doc_subgraph: nx.Graph, news_ids: list[int]):
    n = len(news_ids)
    idx = {make_doc_node(nid): i for i, nid in enumerate(news_ids)}
    A = np.zeros((n, n), dtype=float)

    for u, v, data in doc_subgraph.edges(data=True):
        i = idx.get(u)
        j = idx.get(v)
        if i is not None and j is not None:
            w = data.get("weight", 1.0)
            A[i, j] = w
            A[j, i] = w

    return A


def _estimate_n_clusters(A: np.ndarray, max_k: int = 20) -> int:
    from scipy.linalg import eigh

    n = A.shape[0]
    max_k = min(max_k, n - 1)
    if max_k < 2:
        return 2

    D = np.diag(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-10))
    L = np.eye(n) - D_inv_sqrt @ A @ D_inv_sqrt

    try:
        eigenvalues = eigh(L, eigvals_only=True, subset_by_index=[0, max_k])
        gaps = np.diff(eigenvalues)
        k = int(np.argmax(gaps)) + 1
        return max(2, min(k, max_k))
    except Exception:
        return 5


def cluster_documents(
    G: nx.Graph,
    news_ids: list[int] | None = None,
    n_clusters: int | None = None,
) -> dict[int, int]:
    from graph.builder import build_doc_subgraph

    doc_subgraph = build_doc_subgraph(G)

    if news_ids is None:
        news_ids = []
        for node in doc_subgraph.nodes():
            try:
                nid = int(node.replace("doc_", ""))
                news_ids.append(nid)
            except ValueError:
                pass

    n = len(news_ids)
    if n < 2:
        return {nid: 0 for nid in news_ids}

    A = _get_adjacency_matrix(doc_subgraph, news_ids)

    if n_clusters is None:
        n_clusters = _estimate_n_clusters(A)
        logger.info(f"Auto-estimated n_clusters={n_clusters} (eigengap)")

    n_clusters = max(2, min(n_clusters, n))

    if n <= 5_000:
        result = _spectral_clustering(A, news_ids, n_clusters, G=G)
    else:
        result = _kmeans_clustering(G, news_ids, n_clusters)

    from collections import Counter
    dist = Counter(result.values())
    logger.info(f"Clusters: {dict(sorted(dist.items()))}")

    return result


def _build_tfidf_affinity(news_ids: list[int]) -> tuple[np.ndarray | None, list[int]]:
    """Строит косинусную матрицу сходства по TF-IDF токенам из БД."""
    import json
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from database.database import SessionLocal
    from database.models import News

    with SessionLocal() as db:
        rows = db.query(News.id, News.tokens_json).filter(News.id.in_(news_ids)).all()

    id_to_text = {}
    for nid, tokens_json in rows:
        try:
            tokens = json.loads(tokens_json) if tokens_json else []
        except Exception:
            tokens = []
        id_to_text[nid] = " ".join(tokens) if tokens else ""

    valid_ids = [nid for nid in news_ids if nid in id_to_text]
    texts = [id_to_text[nid] for nid in valid_ids]

    if len(valid_ids) < 2:
        return None, news_ids

    vectorizer = TfidfVectorizer(max_features=5_000, sublinear_tf=True, min_df=2)
    try:
        X = vectorizer.fit_transform(texts)
    except Exception:
        return None, valid_ids

    sim = cosine_similarity(X).astype(float)
    np.fill_diagonal(sim, 0.0)
    return sim, valid_ids


def _spectral_clustering(
    A: np.ndarray,
    news_ids: list[int],
    n_clusters: int,
    G: nx.Graph | None = None,
) -> dict[int, int]:
    """SpectralClustering через sklearn.

    Если dd-граф слишком разрежённый (плотность < 5%), автоматически
    дополняет матрицу смежности TF-IDF косинусным сходством, чтобы
    гарантировать связность и избежать одного доминирующего кластера.
    """
    from sklearn.cluster import SpectralClustering

    n = A.shape[0]
    n_edges = int(np.count_nonzero(A)) // 2
    density = n_edges / max(1, n * (n - 1) / 2)

    affinity = A
    ids = news_ids

    if density < 0.05 and G is not None:
        tfidf_sim, ids = _build_tfidf_affinity(news_ids)
        if tfidf_sim is not None:
            # Переиндексируем A под ids (могли выпасть узлы без токенов)
            id_set = set(ids)
            orig_idx = {nid: i for i, nid in enumerate(news_ids)}
            new_idx = [orig_idx[nid] for nid in ids if nid in orig_idx]
            A_sub = A[np.ix_(new_idx, new_idx)]
            # Комбинируем: 30% граф + 70% TF-IDF (оба нормированы в [0,1])
            if A_sub.max() > 0:
                A_norm = A_sub / A_sub.max()
            else:
                A_norm = A_sub
            affinity = 0.3 * A_norm + 0.7 * tfidf_sim
            logger.info(
                f"dd-граф разрежённый (density={density:.4f}), "
                f"используем комбинированную матрицу (30% граф + 70% TF-IDF)"
            )

    try:
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels="cluster_qr",
            random_state=42,
        )
        labels = sc.fit_predict(affinity)
        return {nid: int(labels[i]) for i, nid in enumerate(ids)}
    except Exception as exc:
        logger.warning(f"SpectralClustering failed: {exc}, falling back to KMeans")
        return _kmeans_on_adjacency(affinity, ids, n_clusters)


def _kmeans_on_adjacency(
    A: np.ndarray,
    news_ids: list[int],
    n_clusters: int,
) -> dict[int, int]:
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(A)
    return {nid: int(labels[i]) for i, nid in enumerate(news_ids)}


def _kmeans_clustering(
    G: nx.Graph,
    news_ids: list[int],
    n_clusters: int,
) -> dict[int, int]:
    """MiniBatchKMeans на TF-IDF токенах — для больших графов."""
    import json
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = []
    valid_ids = []
    for node, data in G.nodes(data=True):
        if data.get("type") != NodeType.DOC:
            continue
        nid = data.get("news_id")
        if nid not in news_ids:
            continue
        tokens = data.get("tokens", [])
        texts.append(" ".join(tokens) if tokens else "пустой")
        valid_ids.append(nid)

    if not texts:
        return {nid: 0 for nid in news_ids}

    vectorizer = TfidfVectorizer(max_features=10_000, sublinear_tf=True)
    X = vectorizer.fit_transform(texts)

    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    return {nid: int(labels[i]) for i, nid in enumerate(valid_ids)}
