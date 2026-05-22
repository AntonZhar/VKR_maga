from fastapi import APIRouter, HTTPException, Query

from api.schemas import GraphInfo, GraphSubgraph, GraphNode, GraphEdge
from graph.serializer import load_graph
from graph.edges import NodeType

router = APIRouter(prefix="/graph", tags=["graph"])


def _require_graph():
    G = load_graph()
    if G is None:
        raise HTTPException(
            status_code=503,
            detail="Граф не найден. Запустите scripts/test_graph.py для построения."
        )
    return G


@router.get("/info", response_model=GraphInfo)
def graph_info():
    G = _require_graph()

    type_count: dict[str, int] = {}
    for _, data in G.nodes(data=True):
        t = data.get("type", "unknown")
        type_count[t] = type_count.get(t, 0) + 1

    edge_type_count: dict[str, int] = {}
    for _, _, data in G.edges(data=True):
        t = data.get("type", "unknown")
        edge_type_count[t] = edge_type_count.get(t, 0) + 1

    return GraphInfo(
        nodes=G.number_of_nodes(),
        edges=G.number_of_edges(),
        doc_nodes=type_count.get(NodeType.DOC, 0),
        word_nodes=type_count.get(NodeType.WORD, 0),
        entity_nodes=type_count.get(NodeType.ENTITY, 0),
        edge_types=edge_type_count,
        cached_at=None,
    )


@router.get("/subgraph/{news_id}", response_model=GraphSubgraph)
def news_subgraph(
    news_id: int,
    depth: int = Query(1, ge=1, le=2, description="Глубина обхода от doc-узла"),
):
    """Возвращает подграф вокруг одной новости (для визуализации)."""
    G = _require_graph()

    from graph.edges import make_doc_node
    root = make_doc_node(news_id)
    if root not in G:
        raise HTTPException(status_code=404, detail=f"Узел doc_{news_id} не найден в графе")

    # BFS до глубины depth
    visited = {root}
    frontier = {root}
    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            for nbr in G.neighbors(node):
                if nbr not in visited:
                    next_frontier.add(nbr)
                    visited.add(nbr)
        frontier = next_frontier

    sub = G.subgraph(visited)

    nodes = []
    for n, data in sub.nodes(data=True):
        nodes.append(GraphNode(
            id=str(n),
            type=data.get("type", "unknown"),
            label=data.get("label", str(n)),
            weight=float(data.get("weight", 1.0)),
        ))

    edges = []
    for u, v, data in sub.edges(data=True):
        edges.append(GraphEdge(
            source=str(u),
            target=str(v),
            type=data.get("type", "unknown"),
            weight=float(data.get("weight", 1.0)),
        ))

    return GraphSubgraph(nodes=nodes, edges=edges)
