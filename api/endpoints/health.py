from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from api.schemas import HealthResponse
from database.database import get_db, check_db_connection
from database.repository import NewsRepository
from graph.serializer import load_graph

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    db_ok = check_db_connection(db)

    news_count = 0
    if db_ok:
        try:
            repo = NewsRepository(db)
            news_count = db.execute(
                __import__("sqlalchemy").text("SELECT COUNT(*) FROM news")
            ).scalar_one()
        except Exception:
            pass

    graph_ok = load_graph() is not None

    status = "ok" if db_ok else "degraded"
    return HealthResponse(
        status=status,
        db_ok=db_ok,
        graph_ok=graph_ok,
        news_count=news_count,
    )
