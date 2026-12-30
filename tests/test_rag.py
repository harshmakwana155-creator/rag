"""Unit tests for chunking, prompt construction, and hybrid BM25/RRF search."""

from app.ingest import chunk_text
from app.rag import (
    ChatTurn,
    RetrievedChunk,
    _bm25_rank_ids,
    build_prompt,
    reciprocal_rank_fusion,
    tokenize,
)


def test_chunk_text_splits_with_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_chunk_text_empty_returns_empty() -> None:
    assert chunk_text("   \n\t  ", chunk_size=100, chunk_overlap=20) == []


def test_build_prompt_includes_citations_and_question() -> None:
    chunks = [
        RetrievedChunk(source="guide.pdf", page=3, chunk=0, text="Python is great."),
    ]
    prompt = build_prompt("What is great?", chunks)
    assert "[guide.pdf, p. 3]" in prompt
    assert "Python is great." in prompt
    assert "Question: What is great?" in prompt


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Invoice #INV-2026: Total $500") == ["invoice", "inv", "2026", "total", "500"]


def test_bm25_ranks_exact_keyword_match_first() -> None:
    ids = ["d1", "d2", "d3"]
    docs = [
        "General overview of cloud architecture.",
        "Project FleetFlow uses PostgreSQL and FastAPI.",
        "Unrelated cooking recipe for pasta.",
    ]
    ranked = _bm25_rank_ids("FleetFlow PostgreSQL", ids, docs, limit=3)
    assert ranked[0] == "d2"


def test_reciprocal_rank_fusion_boosts_shared_hits() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]])
    assert fused[0] == "a"


def test_build_prompt_includes_chat_history() -> None:
    chunks = [RetrievedChunk(source="a.pdf", page=1, chunk=0, text="Project X details.")]
    history = [
        ChatTurn(role="user", content="List the projects"),
        ChatTurn(role="assistant", content="1. Project X"),
    ]
    prompt = build_prompt("Tell me more about it", chunks, history=history)
    assert "Conversation History:" in prompt
    assert "User: List the projects" in prompt
    assert "Assistant: 1. Project X" in prompt

