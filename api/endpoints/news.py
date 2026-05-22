from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.schemas import NewsBase, NewsShort, NewsListResponse
from database.database import get_db
from database.repository import NewsRepository

router = APIRouter(prefix="/news", tags=["news"])


@router.get("", response_model=NewsListResponse)
def list_news(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=200),
    source: str | None = Query(None, description="Фильтр по источнику"),
    db: Session = Depends(get_db),
):
    repo = NewsRepository(db)
    if source:
        items = repo.get_by_source(source, limit=limit)
    else:
        items = repo.get_all(skip=skip, limit=limit)

    from sqlalchemy import text
    total = db.execute(text("SELECT COUNT(*) FROM news WHERE is_duplicate=0")).scalar_one()

    return NewsListResponse(
        total=total,
        items=[NewsShort.model_validate(n) for n in items],
    )


@router.get("/top", response_model=list[NewsShort])
def top_news(
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    repo = NewsRepository(db)
    items = repo.get_top_by_hotness(limit=limit)
    return [NewsShort.model_validate(n) for n in items]


@router.get("/{news_id}", response_model=NewsBase)
def get_news(news_id: int, db: Session = Depends(get_db)):
    repo = NewsRepository(db)
    news = repo.get_by_id(news_id)
    if not news:
        raise HTTPException(status_code=404, detail="Новость не найдена")
    return NewsBase.model_validate(news)
