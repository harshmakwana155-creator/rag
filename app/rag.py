"""Hybrid Retrieval-Augmented Generation pipeline (ChromaDB vector + BM25 keyword + Gemini)."""

import re
from collections import Counter, defaultdict
from typing import Literal

from google.genai import types
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from app.clients import embed_texts, get_chroma_collection, get_genai_client
from app.config import settings

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant that answers questions strictly using the "
    "provided document excerpts. Cite your sources inline as [filename, p. X]. "
    "If the excerpts do not contain enough information to answer, say so clearly."
)


class ChatTurn(BaseModel):
    """A single turn in the conversation history."""

    role: Literal["user", "assistant"]
    content: str


class RetrievedChunk(BaseModel):
    """A single retrieved document chunk with source metadata."""

    source: str
    page: int
    chunk: int
    text: str
    distance: float | None = None


class RAGResponse(BaseModel):
    """Structured RAG answer with supporting source chunks."""

    answer: str
    sources: list[RetrievedChunk]


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[str]:
    """Fuse multiple ranked ID lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    for ids in ranked_lists:
        for rank, doc_id in enumerate(ids, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]


def _bm25_rank_ids(
    question: str,
    ids: list[str],
    documents: list[str],
    limit: int,
) -> list[str]:
    """Return top document IDs ranked by BM25 keyword relevance."""
    query_tokens = tokenize(question)
    if not query_tokens or not documents:
        return []

    corpus_tokens = [tokenize(doc) for doc in documents]
    if not any(corpus_tokens):
        return []

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)
    scored = [
        (doc_id, float(score))
        for doc_id, score in zip(ids, scores)
        if score > 0
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [doc_id for doc_id, _ in scored[:limit]]


def retrieve(question: str, top_k: int = settings.top_k) -> list[RetrievedChunk]:
    """Retrieve top-k chunks using hybrid search (ChromaDB vector + BM25 + RRF)."""
    collection = get_chroma_collection()
    total = collection.count()
    if total == 0:
        return []

    candidate_k = min(max(top_k * 3, 15), total)

    # 1. Semantic vector search
    query_embedding = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    vec_res = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["distances"],
    )
    vec_ids = vec_res.get("ids", [[]])[0]
    vec_dists = dict(zip(vec_ids, vec_res.get("distances", [[]])[0]))

    # 2. BM25 keyword search
    all_records = collection.get(include=["documents", "metadatas"])
    all_ids = all_records.get("ids") or []
    all_docs = all_records.get("documents") or []
    all_metas = all_records.get("metadatas") or []

    bm25_ids = _bm25_rank_ids(question, all_ids, all_docs, limit=candidate_k)

    # 3. Fuse rankings with Reciprocal Rank Fusion
    fused_ids = reciprocal_rank_fusion([vec_ids, bm25_ids])[:top_k]
    by_id = {
        doc_id: (doc, meta)
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
    }

    chunks: list[RetrievedChunk] = []
    for doc_id in fused_ids:
        if doc_id not in by_id:
            continue
        doc, meta = by_id[doc_id]
        dist = vec_dists.get(doc_id)
        chunks.append(
            RetrievedChunk(
                source=str(meta.get("source", "unknown")),
                page=int(meta.get("page", 0)),
                chunk=int(meta.get("chunk", 0)),
                text=doc,
                distance=float(dist) if dist is not None else None,
            )
        )
    return chunks


def build_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[ChatTurn] | None = None,
) -> str:
    """Format retrieved chunks, recent chat history, and the question into a grounded prompt."""
    context_blocks = [
        f"[{c.source}, p. {c.page}]\n{c.text}" for c in chunks
    ]
    context = "\n\n---\n\n".join(context_blocks)

    history_section = ""
    if history:
        recent = history[-6:]
        turns = "\n".join(
            f"{'User' if t.role == 'user' else 'Assistant'}: {t.content}"
            for t in recent
        )
        history_section = f"Conversation History:\n{turns}\n\n"

    return (
        f"{history_section}"
        f"Document Excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def _contextualize_question(question: str, history: list[ChatTurn]) -> str:
    """Rewrite a follow-up question into a standalone search query using recent history."""
    if not history:
        return question

    recent = history[-6:]
    turns = "\n".join(
        f"{'User' if t.role == 'user' else 'Assistant'}: {t.content}"
        for t in recent
    )
    client = get_genai_client()
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=(
            "Given the conversation history and the latest user question, rewrite the "
            "question as a clear standalone search query so it can be understood without "
            "the history. Return only the rewritten query.\n\n"
            f"History:\n{turns}\n\nLatest Question: {question}"
        ),
        config=types.GenerateContentConfig(temperature=0.0),
    )
    rewritten = (response.text or "").strip()
    return rewritten or question


def answer_question(
    question: str,
    top_k: int = settings.top_k,
    history: list[ChatTurn] | None = None,
) -> RAGResponse:
    """Retrieve relevant PDF chunks and generate a grounded answer with Gemini."""
    if get_chroma_collection().count() == 0:
        return RAGResponse(
            answer="No indexed documents found. Please ingest at least one PDF first.",
            sources=[],
        )

    search_query = _contextualize_question(question, history or [])
    chunks = retrieve(search_query, top_k=top_k)
    if not chunks:
        return RAGResponse(
            answer="No matching document excerpts found.",
            sources=[],
        )

    client = get_genai_client()
    prompt = build_prompt(question, chunks, history=history)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )
    return RAGResponse(answer=response.text or "", sources=chunks)


def list_indexed_sources() -> list[dict[str, str | int]]:
    """Return a summary of all indexed PDF filenames and their chunk counts."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    records = collection.get(include=["metadatas"])
    counts = Counter(
        str(meta.get("source", "unknown"))
        for meta in (records.get("metadatas") or [])
    )
    return [
        {"source": name, "chunks": count}
        for name, count in sorted(counts.items())
    ]


def delete_source(source_name: str) -> int:
    """Delete all indexed chunks belonging to a given PDF filename."""
    collection = get_chroma_collection()
    existing = collection.get(where={"source": source_name}, include=[])
    ids = existing.get("ids") or []
    if ids:
        collection.delete(ids=ids)
    return len(ids)
