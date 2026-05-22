"""
Сбор первичного датасета из Telegram-каналов.

Использование:
    python scripts/collect_dataset.py --days 30
    python scripts/collect_dataset.py --days 7
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Сбор новостей из Telegram-каналов",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Глубина сбора в днях (default: 30)",
    )
    args = parser.parse_args()

    # Переопределяем backfill_days из аргумента CLI
    import config.settings as _cfg
    _cfg.settings.parser_backfill_days = args.days

    logger.info("=" * 55)
    logger.info(f"  Сбор датасета за последние {args.days} дней")
    logger.info("=" * 55)
    logger.info("ВАЖНО: при первом запуске Telethon запросит код из SMS.")
    logger.info("После ввода кода сессия сохранится и повторный ввод не нужен.\n")

    from news_parser.telegram_parser import collect_all_channels

    try:
        total = asyncio.run(collect_all_channels())
        logger.success(f"\n  Собрано всего: {total} новостей")
        logger.success("=" * 55)
    except RuntimeError as exc:
        logger.error(str(exc))
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Прервано пользователем")


if __name__ == "__main__":
    main()
