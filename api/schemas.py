from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ─── News ────────────────────────────────────────────────────────────────────

class NewsBase(BaseModel):
    id: int
    source: str
    channel: Optional[str]
    title: Optional[str]
    text: str
    url: Optional[str]
    published_at: datetime
    lang: str
    hotness: float
    novelty: float
    burst: float
    credibility: float
    breadth: float
    materiality: float
    cluster_id: Optional[int]
    is_duplicate: bool

    model_config = {"from_attributes": True}


class NewsShort(BaseModel):
    id: int
    source: str
    title: Optional[str]
    published_at: datetime
    hotness: float
    cluster_id: Optional[int]

    model_config = {"from_attributes": True}


class NewsListResponse(BaseModel):
    total: int
    items: list[NewsShort]


# ─── Graph ────────────────────────────────────────────────────────────────────

class GraphInfo(BaseModel):
    nodes: int
    edges: int
    doc_nodes: int
    word_nodes: int
    entity_nodes: int
    edge_types: dict[str, int]
    cached_at: Optional[str]


class GraphNode(BaseModel):
    id: str
    type: str
    label: str
    weight: float = 1.0


class GraphEdge(BaseModel):
    source: str
    target: str
    type: str
    weight: float


class GraphSubgraph(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


# ─── Analysis ─────────────────────────────────────────────────────────────────

class Keyword(BaseModel):
    word: str
    score: float


class KeywordsResponse(BaseModel):
    news_id: int
    keywords: list[Keyword]


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=50)
    n_sentences: int = Field(3, ge=1, le=10)


class SummarizeResponse(BaseModel):
    summary: str
    n_sentences: int


class BurstItem(BaseModel):
    entity: str
    score: float
    count: int


class BurstsResponse(BaseModel):
    threshold: float
    total: int
    items: list[BurstItem]


class HotnessItem(BaseModel):
    news_id: int
    source: str
    title: Optional[str]
    published_at: datetime
    hotness: float
    components: dict[str, float]


class HotnessResponse(BaseModel):
    items: list[HotnessItem]


class ClusterItem(BaseModel):
    cluster_id: int
    news_ids: list[int]
    size: int


class ClustersResponse(BaseModel):
    n_clusters: int
    clusters: list[ClusterItem]


# ─── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    db_ok: bool
    graph_ok: bool
    news_count: int
    version: str = "1.0.0"
