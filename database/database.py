from collections.abc import Generator

from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from config.settings import settings
from database.models import Base

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},  # нужно для SQLite
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Dependency для FastAPI — даёт сессию БД и закрывает после запроса."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Создаёт все таблицы, если их нет."""
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    logger.success("All tables created.")


def check_db_connection() -> bool:
    """Проверяет доступность БД."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error(f"DB connection failed: {exc}")
        return False
