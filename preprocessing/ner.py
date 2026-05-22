from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

# ── Пути ─────────────────────────────────────────────────────────────────────

_TICKERS_PATH = Path(__file__).resolve().parent.parent / "data" / "tickers.json"

# ── Глобальные объекты Natasha (ленивая инициализация) ────────────────────────

_segmenter = None
_morph_vocab = None
_emb = None
_morph_tagger = None
_ner_tagger = None

# Маппинг название компании → тикер MOEX
_tickers_map: dict[str, str] = {}

# Все известные тикеры (для поиска прямо в тексте: "SBER", "GAZP")
_ticker_values: set[str] = set()

# Регулярное выражение для поиска тикеров латиницей в тексте
_RE_TICKER = re.compile(r"\b([A-Z]{3,5})\b")

# Шумовые «сущности» которые NER ошибочно выделяет из подписей/форматирования
_ENTITY_NOISE: frozenset[str] = frozenset({
    "Ъ", "ЪЪ", "РБК", "ТАСС",  # подписи каналов — уже есть как source
    "...", "—", "«»", "★", "•",
})


def _load_natasha() -> None:
    """Ленивая инициализация моделей Natasha (вызывается один раз)."""
    global _segmenter, _morph_vocab, _emb, _morph_tagger, _ner_tagger

    if _segmenter is not None:
        return

    from natasha import (
        MorphVocab,
        NewsEmbedding,
        NewsMorphTagger,
        NewsNERTagger,
        Segmenter,
    )

    _segmenter = Segmenter()
    _morph_vocab = MorphVocab()
    _emb = NewsEmbedding()
    _morph_tagger = NewsMorphTagger(_emb)
    _ner_tagger = NewsNERTagger(_emb)


def _load_tickers() -> None:
    """Загружает маппинг компаний → тикеры из JSON (один раз)."""
    global _tickers_map, _ticker_values

    if _tickers_map:
        return

    if _TICKERS_PATH.exists():
        with open(_TICKERS_PATH, encoding="utf-8") as f:
            _tickers_map = json.load(f)
        _ticker_values = set(_tickers_map.values())


def _find_ticker(org_name: str) -> Optional[str]:
    """
    Ищет тикер по названию организации.
    Порядок: точное совпадение → частичное вхождение.
    """
    if not org_name:
        return None

    # Точное совпадение
    if org_name in _tickers_map:
        return _tickers_map[org_name]

    org_lower = org_name.lower()

    # Поиск по подстроке
    for name, ticker in _tickers_map.items():
        name_lower = name.lower()
        if len(name_lower) >= 4 and (name_lower in org_lower or org_lower in name_lower):
            return ticker

    return None


# ── Публичный API ─────────────────────────────────────────────────────────────

def extract_entities(text: str) -> dict:
    """
    Извлекает именованные сущности из текста с помощью Natasha NER.

    Возвращает:
    {
        'persons':   [{'text': 'Герман Греф', 'normal': 'Герман Греф'}],
        'orgs':      [{'text': 'Сбербанк',    'normal': 'Сбербанк'}],
        'locations': [{'text': 'Москва',       'normal': 'Москва'}],
        'tickers':   ['SBER', 'GAZP']
    }
    """
    from natasha import Doc

    _load_natasha()
    _load_tickers()

    doc = Doc(text)
    doc.segment(_segmenter)
    doc.tag_morph(_morph_tagger)

    for token in doc.tokens:
        token.lemmatize(_morph_vocab)

    doc.tag_ner(_ner_tagger)

    for span in doc.spans:
        span.normalize(_morph_vocab)

    persons: list[dict] = []
    orgs: list[dict] = []
    locations: list[dict] = []
    tickers_found: set[str] = set()

    seen_spans: set[str] = set()

    for span in doc.spans:
        normal = span.normal or span.text
        entry = {"text": span.text, "normal": normal}

        # Дедупликация по нормализованной форме внутри одной новости
        key = f"{span.type}:{normal}"
        if key in seen_spans:
            continue
        seen_spans.add(key)

        # Фильтр шумовых токенов: слишком короткие или из стоп-списка
        if len(normal.strip()) < 2:
            continue
        if normal.strip().upper() in _ENTITY_NOISE:
            continue

        if span.type == "PER":
            persons.append(entry)
        elif span.type == "ORG":
            orgs.append(entry)
            ticker = _find_ticker(normal) or _find_ticker(span.text)
            if ticker:
                tickers_found.add(ticker)
        elif span.type == "LOC":
            locations.append(entry)

    # Дополнительно: ищем тикеры напрямую в тексте (SBER, GAZP и т.д.)
    for match in _RE_TICKER.finditer(text):
        candidate = match.group(1)
        if candidate in _ticker_values:
            tickers_found.add(candidate)

    return {
        "persons": persons,
        "orgs": orgs,
        "locations": locations,
        "tickers": sorted(tickers_found),
    }
