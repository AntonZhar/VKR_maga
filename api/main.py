from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.endpoints import health, news, graph, analysis

app = FastAPI(
    title="News Graph Analyzer API",
    description="API анализа финансовых новостей на основе графа знаний",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(news.router)
app.include_router(graph.router)
app.include_router(analysis.router)
