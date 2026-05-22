from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from database.models import Entity, GraphSnapshot, News, Source


class NewsRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def add(self, news: News) -> News:
        self.db.add(news)
        self.db.commit()
        self.db.refresh(news)
        return news

    def add_bulk(self, news_list: list[News]) -> int:
        self.db.bulk_save_objects(news_list)
        self.db.commit()
        return len(news_list)

    def get_by_id(self, news_id: int) -> Optional[News]:
        return self.db.query(News).filter(News.id == news_id).first()

    def get_all(self, skip: int = 0, limit: int = 100) -> list[News]:
        return (
            self.db.query(News)
            .order_by(News.published_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

    def get_recent(self, hours: int = 24) -> list[News]:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        return (
            self.db.query(News)
            .filter(News.published_at >= cutoff, News.is_duplicate == False)
            .order_by(News.published_at.desc())
            .all()
        )

    def get_top_by_hotness(self, limit: int = 20) -> list[News]:
        return (
            self.db.query(News)
            .filter(News.is_duplicate == False)
            .order_by(News.hotness.desc())
            .limit(limit)
            .all()
        )

    def get_by_source(self, source: str, limit: int = 100) -> list[News]:
        return (
            self.db.query(News)
            .filter(News.source == source, News.is_duplicate == False)
            .order_by(News.published_at.desc())
            .limit(limit)
            .all()
        )

    def get_by_cluster(self, cluster_id: int) -> list[News]:
        return self.db.query(News).filter(News.cluster_id == cluster_id).all()

    def update_analytics(self, news_id: int, **kwargs) -> None:
        self.db.query(News).filter(News.id == news_id).update(kwargs)
        self.db.commit()

    def mark_duplicate(self, news_id: int, original_id: int) -> None:
        self.db.query(News).filter(News.id == news_id).update(
            {"is_duplicate": True, "duplicate_of": original_id}
        )
        self.db.commit()

    def count(self) -> int:
        return self.db.query(News).count()

    def get_last_id_for_channel(self, channel: str) -> Optional[int]:
        """Возвращает максимальный id из Telegram для инкрементального сбора."""
        row = (
            self.db.query(News)
            .filter(News.channel == channel)
            .order_by(News.published_at.desc())
            .first()
        )
        return row.id if row else None


class EntityRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def add(self, entity: Entity) -> Entity:
        self.db.add(entity)
        self.db.commit()
        self.db.refresh(entity)
        return entity

    def add_bulk(self, entities: list[Entity]) -> None:
        self.db.bulk_save_objects(entities)
        self.db.commit()

    def get_by_news(self, news_id: int) -> list[Entity]:
        return self.db.query(Entity).filter(Entity.news_id == news_id).all()

    def get_by_type(self, entity_type: str, limit: int = 100) -> list[Entity]:
        return (
            self.db.query(Entity)
            .filter(Entity.type == entity_type)
            .limit(limit)
            .all()
        )


class SourceRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def add(self, source: Source) -> Source:
        self.db.add(source)
        self.db.commit()
        self.db.refresh(source)
        return source

    def get_by_name(self, name: str) -> Optional[Source]:
        return self.db.query(Source).filter(Source.name == name).first()

    def get_by_channel(self, tg_channel: str) -> Optional[Source]:
        return self.db.query(Source).filter(Source.tg_channel == tg_channel).first()

    def get_all(self) -> list[Source]:
        return self.db.query(Source).all()

    def seed_default_sources(self) -> None:
        """Заполняет таблицу дефолтными источниками из ТЗ (идемпотентно)."""
        defaults = [
            Source(name="РБК",              type="media",      credibility=0.85, tg_channel="@rbc_news"),
            Source(name="Интерфакс",        type="media",      credibility=0.90, tg_channel="@interfaxonline"),
            Source(name="Московская биржа", type="exchange",   credibility=0.95, tg_channel="@moex_news"),
            Source(name="Ведомости",        type="media",      credibility=0.85, tg_channel="@vedomosti"),
            Source(name="ЦБ РФ",           type="regulator",  credibility=1.00, tg_channel="@cbr_official"),
            Source(name="Forbes Russia",    type="media",      credibility=0.80, tg_channel="@forbesrussia"),
            Source(name="ТАСС",            type="media",      credibility=0.88, tg_channel="@tass_agency"),
            Source(name="Коммерсантъ",     type="media",      credibility=0.87, tg_channel="@kommersant"),
        ]
        for src in defaults:
            if not self.get_by_name(src.name):
                self.db.add(src)
        self.db.commit()


class GraphSnapshotRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def add(self, snapshot: GraphSnapshot) -> GraphSnapshot:
        self.db.add(snapshot)
        self.db.commit()
        self.db.refresh(snapshot)
        return snapshot

    def get_latest(self) -> Optional[GraphSnapshot]:
        return (
            self.db.query(GraphSnapshot)
            .order_by(GraphSnapshot.created_at.desc())
            .first()
        )
