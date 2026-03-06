"""dataGenie backend application entry point."""

from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.datasets import router as datasets_router
from src.api.chat import router as chat_router
from src.api.config import router as config_router
from src.api.export import router as export_router
from src.api.database import router as database_router
from src.core.config import settings
from src.storage.metadata_db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    # Startup: ensure directories and database exist
    settings.datasets_dir.mkdir(parents=True, exist_ok=True)
    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    settings.exports_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    yield
    # Shutdown: cleanup if needed


app = FastAPI(
    title="dataGenie",
    description="AI-powered data analytics API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets_router, prefix="/api/v1/datasets", tags=["datasets"])
app.include_router(chat_router, prefix="/api/v1/chat", tags=["chat"])
app.include_router(config_router, prefix="/api/v1/config", tags=["config"])
app.include_router(export_router, prefix="/api/v1/export", tags=["export"])
app.include_router(database_router, prefix="/api/v1/database", tags=["database"])


@app.get("/api/v1/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}
