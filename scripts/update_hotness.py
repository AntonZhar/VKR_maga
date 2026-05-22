"""
Запускает пакетный расчёт hotness для всех новостей и сохраняет в БД.

Запуск:
    python scripts/update_hotness.py [--limit 500] [--batch 50]
"""
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from loguru import logger
from database.database import SessionLocal
from database.repository import NewsRepository
from graph.serializer import load_graph, save_graph
from graph.builder import build_graph
from analysis.hotness import compute_hotness_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500, help="Макс. новостей")
    parser.add_argument("--batch", type=int, default=100, help="Размер батча")
    args = parser.parse_args()

    db = SessionLocal()
    repo = NewsRepository(db)

    logger.info(f"Загружаем {args.limit} новостей из БД")
    all_news = repo.get_all(limit=args.limit)

    G = load_graph(max_age_minutes=99999)
    if G is None:
        logger.info("Граф не найден — строим")
        G = build_graph(all_news)
        save_graph(G)

    # Обрабатываем батчами
    updated = 0
    for start in range(0, len(all_news), args.batch):
        batch = all_news[start : start + args.batch]
        scores = compute_hotness_batch(batch, G)

        for news_id, (hotness, comp) in scores.items():
            repo.update_analytics(
                news_id,
                hotness=round(hotness, 6),
                novelty=round(comp.get("novelty", 0), 6),
                burst=round(comp.get("burst", 0), 6),
                credibility=round(comp.get("credibility", 0), 6),
                breadth=round(comp.get("breadth", 0), 6),
                materiality=round(comp.get("materiality", 0), 6),
            )
            updated += 1

        logger.info(f"  [{start + len(batch)}/{len(all_news)}] записано")

    db.close()
    logger.success(f"Готово. Обновлено {updated} записей в БД")


if __name__ == "__main__":
    main()
