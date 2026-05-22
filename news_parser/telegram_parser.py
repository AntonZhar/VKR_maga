from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger

from config.settings import settings

BASE_DIR = Path(__file__).resolve().parent.parent
SOURCES_PATH = BASE_DIR / "config" / "sources.yml"
OFFSETS_PATH = BASE_DIR / "data" / "processed" / "channel_offsets.json"


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _load_channels() -> list[dict]:
    """Загружает список каналов из config/sources.yml."""
    with open(SOURCES_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("telegram", {}).get("channels", [])


def _make_client():
    """Создаёт Telethon клиент. Падает с понятной ошибкой если .env не заполнен."""
    from telethon import TelegramClient

    if not settings.telethon_api_id or not settings.telethon_api_hash:
        raise RuntimeError(
            "Telegram credentials not set!\n"
            "Заполни TELETHON_API_ID и TELETHON_API_HASH в файле .env\n"
            "Получить на: https://my.telegram.org/auth"
        )

    session_path = str(BASE_DIR / settings.telethon_session_name)
    return TelegramClient(
        session_path,
        settings.telethon_api_id,
        settings.telethon_api_hash,
    )


def _get_last_msg_id(channel: str) -> int:
    """Читает последний известный Telegram message ID для канала."""
    if not OFFSETS_PATH.exists():
        return 0
    with open(OFFSETS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get(channel, 0)


def _save_last_msg_id(channel: str, msg_id: int) -> None:
    """Сохраняет последний Telegram message ID для инкрементального сбора."""
    OFFSETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    if OFFSETS_PATH.exists():
        with open(OFFSETS_PATH, encoding="utf-8") as f:
            data = json.load(f)
    data[channel] = msg_id
    with open(OFFSETS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _msg_to_dict(msg, channel_info: dict) -> Optional[dict]:
    """Конвертирует Telethon Message в словарь для БД."""
    text = getattr(msg, "text", None) or getattr(msg, "message", None) or ""
    if not text or not text.strip():
        return None

    channel_handle = channel_info["channel"].replace("@", "")
    published_at = msg.date
    if published_at and published_at.tzinfo is not None:
        published_at = published_at.replace(tzinfo=None)

    return {
        "_tg_id": msg.id,
        "source": channel_handle,
        "channel": channel_info["channel"],
        "title": None,
        "text": text.strip(),
        "url": f"https://t.me/{channel_handle}/{msg.id}",
        "published_at": published_at or datetime.utcnow(),
        "lang": "ru",
        "credibility": channel_info.get("credibility", 0.5),
    }


# ── Публичный API ─────────────────────────────────────────────────────────────

async def collect_channel(channel: str, days_back: int = 30) -> list[dict]:
    """
    Собирает сообщения из Telegram-канала за последние days_back дней.
    Возвращает список сырых словарей (без записи в БД).

    При первом запуске Telethon запросит код из SMS.
    """
    from telethon.errors import FloodWaitError

    channels = _load_channels()
    channel_info = next(
        (c for c in channels if c["channel"] == channel),
        {"channel": channel, "name": channel, "type": "media", "credibility": 0.5},
    )

    cutoff = datetime.utcnow() - timedelta(days=days_back)
    results: list[dict] = []
    max_tg_id = 0

    client = _make_client()
    async with client:
        await client.start(phone=settings.telethon_phone)
        logger.info(f"Collecting from {channel} (last {days_back} days)...")

        try:
            async for msg in client.iter_messages(channel):
                pub = getattr(msg, "date", None)
                if pub is None:
                    continue
                if pub.tzinfo is not None:
                    pub = pub.replace(tzinfo=None)
                if pub < cutoff:
                    break  # Telethon идёт от нового к старому — дальше только старее

                item = _msg_to_dict(msg, channel_info)
                if item:
                    results.append(item)
                    if msg.id > max_tg_id:
                        max_tg_id = msg.id

        except FloodWaitError as exc:
            logger.warning(f"FloodWait on {channel}: need to wait {exc.seconds}s")

    if max_tg_id > 0:
        _save_last_msg_id(channel, max_tg_id)

    logger.info(f"Collected {len(results)} messages from {channel}")
    return results


async def get_new_messages(channel: str, last_id: int) -> list[dict]:
    """
    Инкрементальный сбор: возвращает сообщения с Telegram ID > last_id.
    Используется планировщиком для опроса каждые 5 минут.
    """
    from telethon.errors import FloodWaitError

    channels = _load_channels()
    channel_info = next(
        (c for c in channels if c["channel"] == channel),
        {"channel": channel, "name": channel, "type": "media", "credibility": 0.5},
    )

    results: list[dict] = []
    max_tg_id = last_id

    client = _make_client()
    async with client:
        await client.start(phone=settings.telethon_phone)
        logger.info(f"Fetching new messages from {channel} (after id={last_id})...")

        try:
            async for msg in client.iter_messages(channel, min_id=last_id):
                item = _msg_to_dict(msg, channel_info)
                if item:
                    results.append(item)
                    if msg.id > max_tg_id:
                        max_tg_id = msg.id
        except FloodWaitError as exc:
            logger.warning(f"FloodWait on {channel}: {exc.seconds}s")

    if max_tg_id > last_id:
        _save_last_msg_id(channel, max_tg_id)

    logger.info(f"Got {len(results)} new messages from {channel}")
    return results


async def collect_all_channels() -> int:
    """
    Собирает новости из всех каналов из sources.yml.
    Применяет antispam, делает предобработку, сохраняет в БД.
    Возвращает количество сохранённых новостей.
    """
    from telethon.errors import FloodWaitError

    from database.database import SessionLocal
    from database.models import News
    from database.repository import NewsRepository, SourceRepository
    from news_parser.antispam import is_duplicate, should_skip
    from preprocessing.morphology import lemmatize
    from preprocessing.ner import extract_entities

    channels = _load_channels()
    total_saved = 0

    client = _make_client()
    async with client:
        await client.start(phone=settings.telethon_phone)

        for ch_info in channels:
            ch = ch_info["channel"]
            cutoff = datetime.utcnow() - timedelta(days=settings.parser_backfill_days)

            # Определяем credibility из таблицы sources
            with SessionLocal() as db:
                src = SourceRepository(db).get_by_channel(ch)
                credibility = src.credibility if src else ch_info.get("credibility", 0.5)
                recent_texts = [n.text for n in NewsRepository(db).get_recent(hours=72)]

            # Сбор сообщений
            raw_items: list[dict] = []
            max_tg_id = 0
            try:
                async for msg in client.iter_messages(ch):
                    pub = getattr(msg, "date", None)
                    if pub is None:
                        continue
                    if pub.tzinfo is not None:
                        pub = pub.replace(tzinfo=None)
                    if pub < cutoff:
                        break
                    item = _msg_to_dict(msg, ch_info)
                    if item:
                        raw_items.append(item)
                        if msg.id > max_tg_id:
                            max_tg_id = msg.id
            except FloodWaitError as exc:
                logger.warning(f"FloodWait {ch}: {exc.seconds}s — пропускаем канал")
                continue
            except Exception as exc:
                logger.error(f"Error collecting {ch}: {exc}")
                continue

            # Фильтрация, предобработка и сохранение
            saved = 0
            for item in raw_items:
                skip, reason = should_skip(item["text"], item["published_at"])
                if skip:
                    logger.debug(f"  Skip [{reason}]: {item['text'][:50]!r}")
                    continue

                dup = is_duplicate(item["text"], recent_texts)

                tokens = lemmatize(item["text"])
                entities = extract_entities(item["text"])

                news_obj = News(
                    source=item["source"],
                    channel=item["channel"],
                    title=item.get("title"),
                    text=item["text"],
                    url=item["url"],
                    published_at=item["published_at"],
                    lang=item["lang"],
                    tokens_json=json.dumps(tokens, ensure_ascii=False),
                    entities_json=json.dumps(entities, ensure_ascii=False),
                    credibility=credibility,
                    is_duplicate=dup,
                )

                with SessionLocal() as db:
                    NewsRepository(db).add(news_obj)

                recent_texts.append(item["text"])
                saved += 1

            if max_tg_id > 0:
                _save_last_msg_id(ch, max_tg_id)

            total_saved += saved
            logger.success(f"  {ch}: сохранено {saved}/{len(raw_items)}")

    return total_saved
