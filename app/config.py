"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Gemini RAG application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"

    chroma_dir: Path = Path("./data/chroma")
    collection_name: str = "pdf_documents"

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    max_upload_mb: int = 20


settings = Settings()
