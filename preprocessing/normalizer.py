import re

# ── Регулярные выражения ──────────────────────────────────────────────────────

_RE_HTML = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_TG_MENTION = re.compile(r"@\w+")
_RE_HASHTAG = re.compile(r"#\w+")
_RE_EMOJI = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "]+",
    flags=re.UNICODE,
)
_RE_EXTRA_SPACES = re.compile(r"\s+")

# Разделение на предложения: точка/!/?  + пробел + заглавная буква
_RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])")

# Только кириллические и латинские слова (минимум 2 символа)
_RE_WORD = re.compile(r"[а-яёА-ЯЁa-zA-Z]{2,}")


def clean_text(text: str) -> str:
    """Удаляет HTML, URL, упоминания, хэштеги, эмодзи и лишние пробелы."""
    text = _RE_HTML.sub(" ", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_TG_MENTION.sub(" ", text)
    text = _RE_HASHTAG.sub(" ", text)
    text = _RE_EMOJI.sub(" ", text)
    text = _RE_EXTRA_SPACES.sub(" ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Разбивает очищенный текст на предложения."""
    text = clean_text(text)
    sentences = _RE_SENT_SPLIT.split(text)
    return [s.strip() for s in sentences if s.strip()]


def tokenize(text: str) -> list[str]:
    """Возвращает список слов в нижнем регистре (только буквы, >= 2 символа)."""
    text = clean_text(text)
    return [t.lower() for t in _RE_WORD.findall(text)]
