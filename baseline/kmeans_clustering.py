"""
Baseline: кластеризация документов через K-Means на TF-IDF векторах.

Сравнивается с: analysis/clustering.py (SpectralClustering на doc-doc подграфе).

K-Means — классический baseline без использования графовой структуры.
Документы представляются как TF-IDF вектора из пространства слов.
"""
from __future__ import annotations

from loguru import logger


def cluster_kmeans(
    news_list: list,
    n_clusters: int | None = None,
    max_features: int = 5_000,
    random_state: int = 42,
) -> dict[int, int]:
    """
    Кластеризация документов через MiniBatchKMeans на TF-IDF.

    Если n_clusters=None — автоопределение через метод локтя (elbow):
        выбирается k с наибольшим падением инерции.

    Args:
        news_list: список ORM-объектов News или dict с полями id, text
        n_clusters: число кластеров (None = автоопределение)
        max_features: максимум признаков TF-IDF
        random_state: для воспроизводимости

    Returns:
        {news_id: cluster_id}
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import MiniBatchKMeans
    import numpy as np

    def get_text(n) -> str:
        return getattr(n, "text", None) or n.get("text", "") or ""

    def get_id(n) -> int:
        return getattr(n, "id", None) or n.get("id", 0)

    texts = [get_text(n) for n in news_list]
    ids = [get_id(n) for n in news_list]
    num_docs = len(texts)

    if num_docs < 2:
        return {nid: 0 for nid in ids}

    # TF-IDF матрица
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
    )
    X = vectorizer.fit_transform(texts)
    logger.info(f"TF-IDF matrix: {X.shape[0]} docs × {X.shape[1]} features")

    # Автоопределение числа кластеров через метод локтя
    if n_clusters is None:
        n_clusters = _elbow_k(X, max_k=min(20, num_docs - 1), random_state=random_state)
        logger.info(f"Elbow method: auto n_clusters={n_clusters}")

    n_clusters = max(2, min(n_clusters, num_docs))

    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )
    labels = km.fit_predict(X)

    from collections import Counter
    dist = Counter(labels.tolist())
    logger.info(f"K-Means clusters: {dict(sorted(dist.items()))}")

    return {nid: int(label) for nid, label in zip(ids, labels)}


def _elbow_k(X, max_k: int = 20, random_state: int = 42) -> int:
    """
    Метод локтя (Elbow Method): выбирает k с наибольшим
    относительным падением инерции между k и k+1.
    """
    from sklearn.cluster import MiniBatchKMeans
    import numpy as np

    inertias: list[float] = []
    ks = list(range(2, max_k + 1))

    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=5)
        km.fit(X)
        inertias.append(km.inertia_)

    if len(inertias) < 2:
        return 2

    # Нормализованные падения инерции
    drops = [
        (inertias[i] - inertias[i + 1]) / (inertias[0] + 1e-10)
        for i in range(len(inertias) - 1)
    ]
    best_idx = int(max(range(len(drops)), key=lambda i: drops[i]))
    return ks[best_idx]


def get_inertias(
    news_list: list,
    k_range: range | None = None,
    max_features: int = 5_000,
) -> dict[int, float]:
    """
    Возвращает инерцию K-Means для диапазона k.
    Используется для построения Elbow-графика в UI/отчёте.

    Returns:
        {k: inertia}
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import MiniBatchKMeans

    def get_text(n) -> str:
        return getattr(n, "text", None) or n.get("text", "") or ""

    texts = [get_text(n) for n in news_list]
    num_docs = len(texts)

    vectorizer = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=2)
    X = vectorizer.fit_transform(texts)

    if k_range is None:
        k_range = range(2, min(21, num_docs))

    result: dict[int, float] = {}
    for k in k_range:
        if k >= num_docs:
            break
        km = MiniBatchKMeans(n_clusters=k, n_init=5, random_state=42)
        km.fit(X)
        result[k] = round(km.inertia_, 2)

    return result
