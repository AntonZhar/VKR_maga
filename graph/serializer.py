from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path

import networkx as nx
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPH_DIR = BASE_DIR / "data" / "processed"
LATEST_PATH = GRAPH_DIR / "graph_latest.gpickle"


def save_graph(G: nx.Graph, path: Path | None = None) -> Path:
    """Сериализует граф в .gpickle файл."""
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    if path is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        path = GRAPH_DIR / f"graph_{timestamp}.gpickle"

    with open(path, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Всегда обновляем симлинк «последнего»
    with open(LATEST_PATH, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = path.stat().st_size / 1_048_576
    logger.success(f"Graph saved: {path} ({size_mb:.1f} MB)")
    return path


def load_graph(path: Path | None = None, max_age_minutes: int = 15) -> nx.Graph | None:
    """
    Загружает граф из .gpickle.
    Если файл старше max_age_minutes — возвращает None (нужна перестройка).
    """
    if path is None:
        path = LATEST_PATH

    if not path.exists():
        logger.info("No saved graph found, will rebuild.")
        return None

    mtime = datetime.utcfromtimestamp(path.stat().st_mtime)
    age_minutes = (datetime.utcnow() - mtime).total_seconds() / 60

    if max_age_minutes is not None and age_minutes > max_age_minutes:
        logger.info(f"Graph is {age_minutes:.0f} min old (> {max_age_minutes}), will rebuild.")
        return None

    with open(path, "rb") as f:
        G = pickle.load(f)

    logger.info(
        f"Graph loaded from {path.name} "
        f"({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)"
    )
    return G


def graph_info(G: nx.Graph) -> dict:
    """Возвращает словарь с основными метриками графа."""
    from graph.edges import NodeType

    type_counts: dict[str, int] = {"doc": 0, "word": 0, "entity": 0, "unknown": 0}
    for _, data in G.nodes(data=True):
        t = data.get("type", "unknown")
        if hasattr(t, "value"):
            t = t.value
        type_counts[t] = type_counts.get(t, 0) + 1

    edge_type_counts: dict[str, int] = {}
    for _, _, data in G.edges(data=True):
        et = data.get("etype", "unknown")
        if hasattr(et, "value"):
            et = et.value
        edge_type_counts[et] = edge_type_counts.get(et, 0) + 1

    return {
        "nodes_total": G.number_of_nodes(),
        "edges_total": G.number_of_edges(),
        "nodes_by_type": type_counts,
        "edges_by_type": edge_type_counts,
        "is_connected": nx.is_connected(G) if G.number_of_nodes() > 0 else False,
        "components": nx.number_connected_components(G) if G.number_of_nodes() > 0 else 0,
    }
