"""Application configuration loaded from environment variables."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False

    # Data storage
    data_dir: Path = Path("./data")
    max_upload_size_mb: int = 100

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # LLM providers
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-6"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_timeout_seconds: int = 60
    ollama_structured_timeout_seconds: int = 90

    default_llm_provider: Literal["claude", "openai", "ollama"] = "claude"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "analytics.duckdb"


settings = Settings()
