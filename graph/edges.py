from __future__ import annotations

from enum import Enum


class EdgeType(str, Enum):
    DW = "dw"   # doc → word     (TF-IDF)
    WW = "ww"   # word → word    (PMI, окно 5)
    DD = "dd"   # doc → doc      (cosine similarity)
    DE = "de"   # doc → entity   (частота упоминания)
    EE = "ee"   # entity → entity (кол-во общих документов)


class NodeType(str, Enum):
    DOC = "doc"
    WORD = "word"
    ENTITY = "entity"


# ── Пороги и Top-K из ТЗ (раздел 2.2) ───────────────────────────────────────

THRESHOLDS: dict[str, float] = {
    EdgeType.DW: 0.10,
    EdgeType.WW: 0.30,
    EdgeType.DD: 0.50,
}

TOP_K: dict[str, int] = {
    EdgeType.WW: 10,
    EdgeType.DD: 5,
}


def make_doc_node(news_id: int) -> str:
    return f"doc_{news_id}"


def make_word_node(lemma: str) -> str:
    return f"word_{lemma}"


def make_entity_node(entity_text: str, entity_type: str) -> str:
    safe = entity_text.lower().replace(" ", "_")
    return f"ent_{entity_type}_{safe}"
