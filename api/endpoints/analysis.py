from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.schemas import (
    KeywordsResponse, Keyword,
    SummarizeRequest, SummarizeResponse,
    BurstsResponse, BurstItem,
    HotnessResponse, HotnessItem,
    ClustersResponse, ClusterItem,
)
from database.database import get_db
from database.repository import NewsRepository
from graph.serializer import load_graph

router = APIRouter(prefix="/analysis", tags=["analysis"])


def _require_graph():
    G = load_graph()
    if G is None:
        raise HTTPException(
            status_code=503,
            detail="Граф не найден. Запустите scripts/test_graph.py для построения."
        )
    return G


@router.get("/keywords/{news_id}", response_model=KeywordsResponse)
def keywords(
    news_id: int,
    top_k: int = Query(10, ge=1, le=50),
):
    from analysis.keywords import extract_keywords

    G = _require_graph()
    kws = extract_keywords(G, news_id, top_k=top_k)
    if not kws:
        raise HTTPException(status_code=404, detail="Новость не найдена в графе")
    return KeywordsResponse(
        news_id=news_id,
        keywords=[Keyword(**kw) for kw in kws],
    )


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(body: SummarizeRequest):
    from analysis.summarizer import summarize as _summarize

    result = _summarize(body.text, n_sentences=body.n_sentences)
    return SummarizeResponse(summary=result, n_sentences=body.n_sentences)


@router.get("/bursts", response_model=BurstsResponse)
def bursts(
    threshold: float = Query(2.0, ge=0.5, le=10.0),
    limit: int = Query(200, ge=10, le=1000),
    db: Session = Depends(get_db),
):
    from analysis.burst_detection import detect_bursts

    repo = NewsRepository(db)
    news_list = repo.get_all(limit=limit)
    results = detect_bursts(news_list, threshold=threshold)
    return BurstsResponse(
        threshold=threshold,
        total=len(results),
        items=[BurstItem(**r) for r in results],
    )


@router.get("/hotness", response_model=HotnessResponse)
def hotness(
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    from analysis.hotness import compute_hotness_batch

    G = _require_graph()
    repo = NewsRepository(db)
    news_list = repo.get_all(limit=limit)
    scores = compute_hotness_batch(news_list, G)

    items = []
    news_by_id = {getattr(n, "id"): n for n in news_list}
    for news_id, (score, components) in sorted(scores.items(), key=lambda x: -x[1][0]):
        news = news_by_id.get(news_id)
        if news is None:
            continue
        items.append(HotnessItem(
            news_id=news_id,
            source=news.source,
            title=news.title,
            published_at=news.published_at,
            hotness=score,
            components=components,
        ))
    return HotnessResponse(items=items)


@router.get("/clusters", response_model=ClustersResponse)
def clusters(
    limit: int = Query(200, ge=10, le=2000),
    n_clusters: int | None = Query(None, ge=2, le=50),
    db: Session = Depends(get_db),
):
    from analysis.clustering import cluster_documents
    from collections import defaultdict

    G = _require_graph()

    # Список news_id из графа
    news_ids = []
    for node, data in G.nodes(data=True):
        if data.get("type") == "doc":
            nid = data.get("news_id")
            if nid is not None:
                news_ids.append(nid)

    news_ids = news_ids[:limit]
    assignments = cluster_documents(G, news_ids=news_ids, n_clusters=n_clusters)

    grouped: dict[int, list[int]] = defaultdict(list)
    for nid, cid in assignments.items():
        grouped[cid].append(nid)

    cluster_list = [
        ClusterItem(cluster_id=cid, news_ids=nids, size=len(nids))
        for cid, nids in sorted(grouped.items())
    ]
    return ClustersResponse(n_clusters=len(cluster_list), clusters=cluster_list)
