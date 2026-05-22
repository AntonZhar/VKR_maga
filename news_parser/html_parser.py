from __future__ import annotations

import re
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from loguru import logger

# ── Конфигурация ──────────────────────────────────────────────────────────────

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}

_JUNK_TAGS = ["script", "style", "nav", "header", "footer", "aside", "noscript"]
_MIN_TEXT_LENGTH = 200

# CSS-классы, характерные для контентных блоков
_CONTENT_CLASS_RE = re.compile(
    r"article|content|body|text|main|news|story|post", re.IGNORECASE
)


# ── Вспомогательные функции ───────────────────────────────────────────────────

def _extract_domain(url: str) -> str:
    """Извлекает домен из URL (без www.)."""
    parsed = urlparse(url)
    return parsed.netloc.replace("www.", "")


def _extract_text(soup: BeautifulSoup) -> str:
    """Ищет основной текст страницы: article → div[content] → body."""
    # Удаляем мусорные теги
    for tag in soup(_JUNK_TAGS):
        tag.decompose()

    # 1. Тег <article>
    article = soup.find("article")
    if article:
        return article.get_text(separator=" ", strip=True)

    # 2. div с контентным классом
    for tag in soup.find_all("div", class_=True):
        classes = " ".join(tag.get("class", []))
        if _CONTENT_CLASS_RE.search(classes):
            text = tag.get_text(separator=" ", strip=True)
            if len(text) >= _MIN_TEXT_LENGTH:
                return text

    # 3. Fallback: весь body
    if soup.body:
        return soup.body.get_text(separator=" ", strip=True)

    return ""


def _extract_title(soup: BeautifulSoup) -> str:
    """Извлекает заголовок: og:title → h1 → title."""
    og = soup.find("meta", property="og:title")
    if og and og.get("content"):
        return og["content"].strip()

    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)

    if soup.title:
        return soup.title.get_text(strip=True)

    return ""


def _clean(text: str) -> str:
    """Убирает лишние пробелы."""
    return re.sub(r"\s+", " ", text).strip()


# ── Публичный API ─────────────────────────────────────────────────────────────

async def parse_url(url: str) -> Optional[dict]:
    """
    Парсит одну страницу и возвращает словарь для БД.
    Возвращает None если страница недоступна или текст слишком короткий.
    """
    try:
        async with httpx.AsyncClient(
            headers=_HEADERS,
            timeout=15.0,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.warning(f"HTTP {exc.response.status_code} for {url}")
        return None
    except Exception as exc:
        logger.warning(f"Failed to fetch {url}: {exc}")
        return None

    soup = BeautifulSoup(resp.text, "lxml")

    title = _clean(_extract_title(soup))
    text = _clean(_extract_text(soup))

    if len(text) < _MIN_TEXT_LENGTH:
        logger.debug(f"Text too short ({len(text)} chars): {url}")
        return None

    return {
        "source": _extract_domain(url),
        "channel": None,
        "title": title[:500] if title else None,
        "text": text[:15_000],        # ограничиваем 15 тыс. символов
        "url": url,
        "published_at": datetime.utcnow(),
        "lang": "ru",
        "credibility": 0.5,
    }


async def parse_urls(urls: list[str]) -> list[dict]:
    """Парсит список URL и возвращает успешные результаты."""
    results: list[dict] = []
    for url in urls:
        item = await parse_url(url)
        if item:
            results.append(item)
    return results
