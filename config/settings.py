from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram
    telethon_api_id: int = 0
    telethon_api_hash: str = ""
    telethon_phone: str = ""
    telethon_session_name: str = "news_graph"

    # БД
    database_url: str = f"sqlite:///{BASE_DIR}/news.db"

    # Парсер
    parser_interval_minutes: int = 5
    parser_backfill_days: int = 30
    antispam_threshold: float = 0.85

    # Граф
    graph_threshold_dw: float = 0.1
    graph_threshold_ww: float = 0.3
    graph_threshold_dd: float = 0.35
    graph_top_k_ww: int = 10
    graph_top_k_dd: int = 5
    pagerank_alpha: float = 0.85
    pagerank_max_iter: int = 100

    # Эмбеддинги
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Hotness-веса
    hotness_w1: float = 0.25  # novelty
    hotness_w2: float = 0.30  # burst
    hotness_w3: float = 0.20  # credibility
    hotness_w4: float = 0.15  # breadth
    hotness_w5: float = 0.10  # materiality

    # Сервисы
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    streamlit_port: int = 8501


settings = Settings()
