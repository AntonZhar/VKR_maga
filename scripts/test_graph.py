"""
Тестирование graph/builder.py на 100 новостях из БД.
Запуск: python scripts/test_graph.py

Опции:
    --limit N     кол-во новостей (default: 100)
    --save        сохранить граф в data/processed/
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    SEP = "─" * 60

    # ── Загрузка новостей из БД ───────────────────────────────────────────────

    from database.database import SessionLocal
    from database.repository import NewsRepository

    with SessionLocal() as db:
        repo = NewsRepository(db)
        total_in_db = repo.count()
        news_list = repo.get_all(skip=0, limit=args.limit)

    logger.info(f"Всего новостей в БД: {total_in_db}")
    logger.info(f"Загружаем для теста: {len(news_list)}")

    if not news_list:
        logger.error("БД пуста. Сначала запусти: python scripts/collect_dataset.py --days 30")
        sys.exit(1)

    # Проверяем что у новостей есть tokens_json
    no_tokens = sum(1 for n in news_list if not n.tokens_json)
    if no_tokens > 0:
        logger.warning(
            f"{no_tokens}/{len(news_list)} новостей без tokens_json — "
            "предобработка не запускалась при сборе."
        )

    # ── Построение графа ──────────────────────────────────────────────────────

    print(f"\n{'ПОСТРОЕНИЕ ГРАФА':^60}")
    print(SEP)

    from graph.builder import build_graph, build_doc_subgraph, build_word_subgraph
    from graph.serializer import graph_info, save_graph

    G = build_graph(news_list)

    # ── Статистика ────────────────────────────────────────────────────────────

    print(f"\n{'СТАТИСТИКА ГРАФА':^60}")
    print(SEP)

    info = graph_info(G)

    print(f"  Узлы всего  : {info['nodes_total']:>8,}")
    print(f"  Рёбра всего : {info['edges_total']:>8,}")
    print()
    print("  Узлы по типам:")
    for t, cnt in info["nodes_by_type"].items():
        print(f"    {t:10s}: {cnt:>7,}")
    print()
    print("  Рёбра по типам:")
    for et, cnt in info["edges_by_type"].items():
        print(f"    {et:10s}: {cnt:>7,}")
    print()
    print(f"  Связных компонент : {info['components']}")

    # ── Проверка подграфов ────────────────────────────────────────────────────

    print(f"\n{'ПРОВЕРКА ПОДГРАФОВ':^60}")
    print(SEP)

    # word subgraph
    first_news = news_list[0]
    word_sub = build_word_subgraph(G, news_id=first_news.id)
    print(f"  Word subgraph (news #{first_news.id}): {word_sub.number_of_nodes()} узлов, {word_sub.number_of_edges()} рёбер")

    # doc subgraph
    doc_sub = build_doc_subgraph(G)
    print(f"  Doc  subgraph        : {doc_sub.number_of_nodes()} узлов, {doc_sub.number_of_edges()} рёбер")

    # ── Пример: топ-5 слов по степени ────────────────────────────────────────

    print(f"\n{'ТОП-10 СЛОВ ПО СТЕПЕНИ УЗЛА':^60}")
    print(SEP)

    word_nodes = [(n, G.degree(n)) for n, d in G.nodes(data=True) if d.get("type") == "word"]
    top_words = sorted(word_nodes, key=lambda x: x[1], reverse=True)[:10]
    for node, deg in top_words:
        label = G.nodes[node].get("label", node)
        print(f"  {label:25s}  degree={deg}")

    # ── Пример: топ-5 сущностей по степени ───────────────────────────────────

    print(f"\n{'ТОП-10 СУЩНОСТЕЙ ПО СТЕПЕНИ УЗЛА':^60}")
    print(SEP)

    ent_nodes = [(n, G.degree(n)) for n, d in G.nodes(data=True) if d.get("type") == "entity"]
    top_ents = sorted(ent_nodes, key=lambda x: x[1], reverse=True)[:10]
    for node, deg in top_ents:
        label = G.nodes[node].get("label", node)
        etype = G.nodes[node].get("ent_type", "?")
        print(f"  [{etype:6s}] {label:22s}  degree={deg}")

    # ── Сохранение ────────────────────────────────────────────────────────────

    if args.save:
        print(f"\n{'СОХРАНЕНИЕ ГРАФА':^60}")
        print(SEP)
        path = save_graph(G)
        print(f"  Сохранено: {path}")

    print(f"\n{SEP}")
    print("  Граф построен успешно! Этап 4 пройден.")
    print(SEP)


if __name__ == "__main__":
    main()
