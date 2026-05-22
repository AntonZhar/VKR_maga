"""
Этап 5 — тест всех модулей анализа:
  keywords, summarizer, burst_detection, hotness, clustering

Запуск:
    python scripts/test_analysis.py [--limit 100]
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from database.database import SessionLocal
from database.repository import NewsRepository
from graph.serializer import load_graph, save_graph
from graph.builder import build_graph
from loguru import logger


def load_or_build_graph(limit: int):
    """Загружает кеш-граф или пересобирает из БД."""
    G = load_graph(max_age_minutes=99999)
    if G is not None:
        return G

    logger.info(f"Граф не найден — строим из {limit} новостей")
    db = SessionLocal()
    try:
        repo = NewsRepository(db)
        news_list = repo.get_all(limit=limit)
    finally:
        db.close()

    if not news_list:
        logger.error("В БД нет новостей — запустите collect_dataset.py")
        sys.exit(1)

    G = build_graph(news_list)
    save_graph(G)
    return G


def test_keywords(G, news_id: int):
    from analysis.keywords import extract_keywords

    kws = extract_keywords(G, news_id, top_k=10)
    print(f"\n=== Ключевые слова (news_id={news_id}) ===")
    for i, kw in enumerate(kws, 1):
        print(f"  {i:2}. {kw['word']:<25} {kw['score']:.4f}")
    assert len(kws) > 0, "Ключевые слова не найдены"
    logger.success("keywords OK")


def test_summarizer():
    from analysis.summarizer import summarize

    text = (
        "Центральный банк России повысил ключевую ставку до 16 процентов. "
        "Регулятор принял это решение на фоне ускорения инфляции. "
        "Инфляция в декабре составила 7,4 процента в годовом исчислении. "
        "Эксперты ожидали повышения ставки на заседании в пятницу. "
        "Банк России будет оценивать целесообразность дальнейшего повышения ставки. "
        "Ставка остаётся на рекордно высоком уровне с 2014 года."
    )
    summary = summarize(text, n_sentences=3)
    print(f"\n=== Суммаризация ===")
    print(f"  Исходный текст: {len(text)} символов, {len(text.split('.'))} предложений")
    print(f"  Саммари: {summary}")
    assert len(summary) > 0, "Пустой саммари"
    logger.success("summarizer OK")


def test_burst_detection(news_list):
    from analysis.burst_detection import detect_bursts

    bursts = detect_bursts(news_list[:200], threshold=1.5)
    print(f"\n=== Burst Detection (threshold=1.5) ===")
    if not bursts:
        print("  Выбросов не обнаружено (слишком мало новостей или ровный поток)")
    else:
        for i, item in enumerate(bursts[:5], 1):
            print(f"  {i}. {item['entity']:<25} burst={item['score']:.3f}  count={item['count']}")
    logger.success("burst_detection OK")


def test_hotness(G, news_list):
    from analysis.hotness import compute_hotness_batch

    sample = news_list[:20]
    scores = compute_hotness_batch(sample, G)
    print(f"\n=== Hotness Scores (топ-5) ===")
    top = sorted(scores.items(), key=lambda x: x[1][0], reverse=True)[:5]
    for news_id, (score, breakdown) in top:
        print(f"  news_id={news_id:<6} H={score:.4f}  {breakdown}")
    all_scores = [v[0] for v in scores.values()]
    assert all(0.0 <= s <= 1.0 for s in all_scores), "Score выходит за [0,1]"
    logger.success("hotness OK")


def test_clustering(G, news_list):
    from analysis.clustering import cluster_documents
    import networkx as nx

    news_ids = []
    for node, data in G.nodes(data=True):
        if data.get("type") == "doc":
            nid = data.get("news_id")
            if nid is not None:
                news_ids.append(nid)

    if len(news_ids) < 4:
        logger.warning(f"Слишком мало doc-узлов ({len(news_ids)}) — пропускаем тест")
        return

    assignments = cluster_documents(G, news_ids=news_ids[:100])
    cluster_ids = set(assignments.values())

    print(f"\n=== Кластеризация ===")
    print(f"  Документов: {len(assignments)}")
    print(f"  Кластеров: {len(cluster_ids)}")

    from collections import Counter
    dist = Counter(assignments.values())
    for cid, cnt in sorted(dist.items()):
        print(f"  Кластер {cid}: {cnt} документов")

    assert len(cluster_ids) >= 2, "Меньше 2 кластеров"
    logger.success("clustering OK")


def main():
    parser = argparse.ArgumentParser(description="Тест модулей анализа")
    parser.add_argument("--limit", type=int, default=150, help="Лимит новостей для графа")
    args = parser.parse_args()

    logger.info(f"Загрузка данных (limit={args.limit})")
    db = SessionLocal()
    try:
        repo = NewsRepository(db)
        news_list = repo.get_all(limit=args.limit)
    finally:
        db.close()

    if not news_list:
        logger.error("Нет новостей в БД")
        sys.exit(1)

    logger.info(f"Загружено {len(news_list)} новостей")

    G = load_or_build_graph(args.limit)
    logger.info(f"Граф: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер")

    # Находим первый doc-узел с реальным news_id
    sample_news_id = None
    for node, data in G.nodes(data=True):
        if data.get("type") == "doc":
            sample_news_id = data.get("news_id")
            break

    if sample_news_id is None:
        logger.error("В графе нет doc-узлов")
        sys.exit(1)

    print(f"\nИспользуем news_id={sample_news_id} для тестов keywords/summarizer")

    # Тесты
    test_keywords(G, sample_news_id)
    test_summarizer()
    test_burst_detection(news_list)
    test_hotness(G, news_list)
    test_clustering(G, news_list)

    print("\n" + "=" * 50)
    logger.success("ВСЕ ТЕСТЫ ЭТАПА 5 ПРОШЛИ УСПЕШНО")


if __name__ == "__main__":
    main()
