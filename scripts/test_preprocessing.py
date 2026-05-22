"""
Тестирование модулей preprocessing на 5 реальных финансовых новостях.
Запуск: python scripts/test_preprocessing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.normalizer import clean_text, split_sentences, tokenize
from preprocessing.morphology import lemmatize, get_pos_tags
from preprocessing.ner import extract_entities

# ── 5 тестовых текстов ────────────────────────────────────────────────────────

TEXTS = [
    (
        "Сбербанк повысил ставку по вкладам до 15% годовых. "
        "Герман Греф заявил, что это решение поддержит привлечение средств населения. "
        "Акции SBER выросли на 1.2% на Московской бирже."
    ),
    (
        "Газпром отчитался о снижении экспорта газа в Европу на 40% по итогам 2023 года. "
        "Акции GAZP упали на 3% после выхода отчётности. "
        "Аналитики ожидают дальнейшего давления на котировки."
    ),
    (
        "ЦБ РФ оставил ключевую ставку на уровне 16%. "
        "Эльвира Набиуллина подчеркнула, что пауза необходима для оценки инфляционных рисков. "
        "Решение совпало с прогнозами большинства участников рынка."
    ),
    (
        "Норникель объявил о сокращении дивидендных выплат на 2024 год. "
        "Владимир Потанин прокомментировал решение совета директоров. "
        "GMKN торгуется у минимумов с 2020 года на фоне снижения цен на никель."
    ),
    (
        "Лукойл рассматривает возможность обратного выкупа акций на сумму 3 млрд долларов. "
        "Инвесторы позитивно восприняли новость: LKOH подорожал на 4.5%. "
        "Аналитики Goldman Sachs повысили целевую цену акций нефтяной компании."
    ),
]

SEP = "─" * 65


def test_normalizer(text: str) -> None:
    print("\n[NORMALIZER]")
    cleaned = clean_text(text)
    print(f"  Cleaned  : {cleaned[:120]}...")
    sentences = split_sentences(text)
    print(f"  Sentences: {len(sentences)} шт.")
    for i, s in enumerate(sentences, 1):
        print(f"    {i}. {s}")
    tokens = tokenize(text)
    print(f"  Tokens   : {tokens[:15]} ...")


def test_morphology(text: str) -> None:
    print("\n[MORPHOLOGY]")
    lemmas = lemmatize(text)
    print(f"  Lemmas (NOUN+ADJF): {lemmas[:15]}")
    pos_tags = get_pos_tags(text)
    print(f"  POS tags          : {pos_tags[:10]}")


def test_ner(text: str) -> None:
    print("\n[NER]")
    result = extract_entities(text)
    print(f"  Persons  : {[e['normal'] for e in result['persons']]}")
    print(f"  Orgs     : {[e['normal'] for e in result['orgs']]}")
    print(f"  Locations: {[e['normal'] for e in result['locations']]}")
    print(f"  Tickers  : {result['tickers']}")


def main() -> None:
    print("=" * 65)
    print("  Тестирование preprocessing (Этап 2)")
    print("=" * 65)
    print("ВАЖНО: первый запуск может занять ~30 сек — загружаются модели Natasha\n")

    for i, text in enumerate(TEXTS, 1):
        print(f"\n{SEP}")
        print(f"  ТЕКСТ №{i}")
        print(SEP)
        print(f"  '{text[:80]}...'")

        test_normalizer(text)
        test_morphology(text)
        test_ner(text)

    print(f"\n{SEP}")
    print("  Все 5 текстов обработаны успешно!")
    print(SEP)


if __name__ == "__main__":
    main()
