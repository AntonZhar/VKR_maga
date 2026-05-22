from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class News(Base):
    __tablename__ = "news"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    channel: Mapped[Optional[str]] = mapped_column(Text)
    title: Mapped[Optional[str]] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[Optional[str]] = mapped_column(Text)
    published_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    lang: Mapped[str] = mapped_column(Text, default="ru")

    # Предобработка
    tokens_json: Mapped[Optional[str]] = mapped_column(Text)      # JSON: список лемм
    entities_json: Mapped[Optional[str]] = mapped_column(Text)    # JSON: {persons, orgs, ...}

    # Аналитика
    keywords_json: Mapped[Optional[str]] = mapped_column(Text)    # JSON: [{"word": ..., "score": ...}]
    summary: Mapped[Optional[str]] = mapped_column(Text)
    cluster_id: Mapped[Optional[int]] = mapped_column(Integer)

    # Hotness-компоненты
    hotness: Mapped[float] = mapped_column(Float, default=0.0)
    novelty: Mapped[float] = mapped_column(Float, default=0.0)
    burst: Mapped[float] = mapped_column(Float, default=0.0)
    credibility: Mapped[float] = mapped_column(Float, default=0.5)
    breadth: Mapped[float] = mapped_column(Float, default=0.0)
    materiality: Mapped[float] = mapped_column(Float, default=0.0)

    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    duplicate_of: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("news.id"))

    entities: Mapped[list["Entity"]] = relationship(
        "Entity", back_populates="news", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<News id={self.id} source={self.source!r} published_at={self.published_at}>"


class Entity(Base):
    __tablename__ = "entities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    news_id: Mapped[int] = mapped_column(Integer, ForeignKey("news.id", ondelete="CASCADE"))
    type: Mapped[str] = mapped_column(Text, nullable=False)   # PER | ORG | LOC | TICKER
    text: Mapped[str] = mapped_column(Text, nullable=False)   # нормализованная форма
    raw_text: Mapped[Optional[str]] = mapped_column(Text)
    start_pos: Mapped[Optional[int]] = mapped_column(Integer)
    end_pos: Mapped[Optional[int]] = mapped_column(Integer)

    news: Mapped["News"] = relationship("News", back_populates="entities")

    def __repr__(self) -> str:
        return f"<Entity type={self.type!r} text={self.text!r}>"


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    type: Mapped[str] = mapped_column(Text, nullable=False)   # regulator | exchange | media | trader
    credibility: Mapped[float] = mapped_column(Float, default=0.5)
    tg_channel: Mapped[Optional[str]] = mapped_column(Text)
    url: Mapped[Optional[str]] = mapped_column(Text)

    def __repr__(self) -> str:
        return f"<Source name={self.name!r} credibility={self.credibility}>"


class GraphSnapshot(Base):
    __tablename__ = "graph_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    nodes_count: Mapped[Optional[int]] = mapped_column(Integer)
    edges_count: Mapped[Optional[int]] = mapped_column(Integer)
    news_count: Mapped[Optional[int]] = mapped_column(Integer)
    file_path: Mapped[Optional[str]] = mapped_column(Text)

    def __repr__(self) -> str:
        return f"<GraphSnapshot id={self.id} nodes={self.nodes_count} edges={self.edges_count}>"
