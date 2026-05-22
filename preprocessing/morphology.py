from __future__ import annotations

from typing import Optional

# ── Стоп-слова (русский язык) ─────────────────────────────────────────────────

STOPWORDS: frozenset[str] = frozenset({
    # Служебные слова
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как",
    "а", "то", "все", "она", "так", "его", "но", "да", "ты", "к",
    "у", "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было",
    "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь",
    "когда", "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни",
    "быть", "был", "него", "до", "вас", "нибудь", "опять", "уж", "вам",
    "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они",
    "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их",
    "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз",
    "тоже", "себе", "под", "будет", "ж", "тогда", "кто", "этот",
    "того", "потому", "этого", "какой", "совсем", "ним", "здесь",
    "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при",
    "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них",
    "какая", "много", "разве", "три", "эту", "моя", "впрочем",
    "хорошо", "свою", "этой", "перед", "иногда", "лучше", "чуть",
    "том", "нельзя", "такой", "им", "более", "всегда", "конечно",
    "всю", "между", "об", "это", "при", "за", "тот", "всё", "ещё",
    # Местоимения и местоименные прилагательные (шум в финансовых текстах)
    "который", "которая", "которое", "которые", "свой", "своя", "своё",
    "своих", "свои", "весь", "вся", "всё", "такой", "такая", "такое",
    "такие", "каждый", "каждая", "каждое", "любой", "любая", "любое",
    "иной", "иная", "иное", "некоторый", "данный", "данная", "данное",
    "сам", "самый", "этот", "эта", "это", "эти",
    # Числительные и единицы
    "год", "лет", "млрд", "млн", "тыс", "руб", "рублей",
    "рубль", "процент", "процентов", "январь", "февраль", "март",
    "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь",
    "ноябрь", "декабрь",
    # Общие слова без финансовой специфики
    "компания", "страна", "президент", "министр", "правительство",
    "заявить", "сообщить", "отметить", "подчеркнуть", "рассказать",
    "также", "однако", "поэтому", "кроме", "именно", "либо",
})

# Части речи Natasha (NOUN=существительное, ADJF/ADJ=прилагательное)
TARGET_POS: frozenset[str] = frozenset({"NOUN", "ADJF", "ADJ"})

# ── Ленивая инициализация Natasha segmenter + morph vocab ─────────────

_morph = None
_segmenter = None
_tagger = None


def _get_morph():
    """Natasha Segmenter + NewsEmbedding + NewsMorphTagger + MorphVocab, создаются один раз."""
    global _morph, _segmenter, _tagger
    if _morph is None:
        from natasha import Segmenter, MorphVocab, NewsMorphTagger, NewsEmbedding
        _segmenter = Segmenter()
        _emb = NewsEmbedding()
        _tagger = NewsMorphTagger(_emb)
        _morph = MorphVocab()
    return _segmenter, _tagger, _morph


# ── Публичные функции ─────────────────────────────────────────────────────────

def lemmatize(text: str, pos_filter: bool = True) -> list[str]:
    """
    Лемматизирует текст через Natasha MorphVocab.

    pos_filter=True → оставляет только NOUN + ADJ.
    Возвращает список лемм в нижнем регистре без стоп-слов.
    """
    from natasha import Doc

    segmenter, tagger, morph = _get_morph()
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_morph(tagger)

    result: list[str] = []
    for token in doc.tokens:
        token.lemmatize(morph)
        lemma = (token.lemma or token.text).lower()
        pos = token.pos  # Natasha: NOUN, ADJ, VERB, ...

        if len(lemma) < 2:
            continue
        if lemma in STOPWORDS:
            continue
        if pos_filter and pos not in TARGET_POS:
            continue

        result.append(lemma)

    return result


def get_pos_tags(text: str) -> list[tuple[str, str]]:
    """
    Возвращает список (лемма, часть_речи) для NOUN и ADJ.
    Используется при построении графа слов.
    """
    from natasha import Doc

    segmenter, tagger, morph = _get_morph()
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_morph(tagger)

    result: list[tuple[str, str]] = []
    for token in doc.tokens:
        token.lemmatize(morph)
        pos = token.pos
        if pos in TARGET_POS:
            lemma = (token.lemma or token.text).lower()
            result.append((lemma, pos))

    return result
