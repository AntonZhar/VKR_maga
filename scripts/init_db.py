import sys
from pathlib import Path

# Добавляем корень проекта в PYTHONPATH (нужно при запуске напрямую)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.database import check_db_connection, init_db, SessionLocal
from database.repository import SourceRepository
from loguru import logger


def main() -> None:
    logger.info("=== Инициализация базы данных ===")

    # 1. Проверяем соединение
    if not check_db_connection():
        logger.error("Не удалось подключиться к БД. Проверь DATABASE_URL в .env")
        sys.exit(1)

    # 2. Создаём таблицы
    init_db()

    # 3. Заполняем дефолтные источники
    with SessionLocal() as db:
        repo = SourceRepository(db)
        repo.seed_default_sources()
        sources = repo.get_all()
        logger.info(f"Источников в БД: {len(sources)}")
        for src in sources:
            logger.info(f"  [{src.type:10s}] {src.name:25s} credibility={src.credibility}")

    logger.success("=== БД готова к работе ===")


if __name__ == "__main__":
    main()
