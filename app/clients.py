"""Shared Gemini and ChromaDB client helpers."""

from functools import lru_cache

import chromadb
from google import genai
from google.genai import types

from app.config import settings


def get_genai_client() -> genai.Client:
    """Return an authenticated Google GenAI client."""
    if not settings.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file or environment."
        )
    return genai.Client(api_key=settings.gemini_api_key)


@lru_cache(maxsize=1)
def get_chroma_collection() -> chromadb.Collection:
    """Return the persistent ChromaDB collection for PDF chunks."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 100,
) -> list[list[float]]:
    """Generate embeddings for a list of texts using the Gemini API."""
    if not texts:
        return []

    client = get_genai_client()
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        all_embeddings.extend(emb.values for emb in response.embeddings)

    return all_embeddings
