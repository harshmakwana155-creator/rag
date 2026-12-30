"""PDF text extraction (with Gemini Vision OCR fallback), chunking, and ChromaDB ingestion."""

import hashlib
import io
from pathlib import Path

import pymupdf
from google.genai import types
from pypdf import PdfReader

from app.clients import embed_texts, get_chroma_collection, get_genai_client
from app.config import settings

MIN_SELECTABLE_TEXT_CHARS = 20
OCR_PROMPT = (
    "Extract all readable text from this scanned document page accurately. "
    "Return only the extracted text without commentary."
)


def chunk_text(
    text: str,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[str]:
    """Split text into overlapping chunks, preferring natural whitespace boundaries."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _ocr_page_image(png_bytes: bytes) -> str:
    """Use Gemini multimodal vision to extract text from a rendered PDF page."""
    client = get_genai_client()
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=[
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            OCR_PROMPT,
        ],
    )
    return (response.text or "").strip()


def _extract_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Extract 1-indexed (page_number, text) pairs, falling back to Vision OCR on scanned pages."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []
    pdf_doc: pymupdf.Document | None = None

    try:
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if len(text) < MIN_SELECTABLE_TEXT_CHARS:
                if pdf_doc is None:
                    pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                pix = pdf_doc[idx - 1].get_pixmap(dpi=150)
                ocr_text = _ocr_page_image(pix.tobytes("png"))
                if len(ocr_text) > len(text):
                    text = ocr_text
            if text:
                pages.append((idx, text))
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    return pages


def _index_pages(pages: list[tuple[int, str]], source_name: str) -> int:
    """Chunk, embed, and upsert extracted PDF pages into ChromaDB."""
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    source_hash = hashlib.sha256(source_name.encode("utf-8")).hexdigest()[:12]

    for page_num, page_text in pages:
        for chunk_idx, chunk in enumerate(chunk_text(page_text)):
            ids.append(f"{source_hash}-p{page_num}-c{chunk_idx}")
            documents.append(chunk)
            metadatas.append(
                {
                    "source": source_name,
                    "page": page_num,
                    "chunk": chunk_idx,
                }
            )

    if not documents:
        return 0

    embeddings = embed_texts(documents, task_type="RETRIEVAL_DOCUMENT")
    collection = get_chroma_collection()
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(documents)


def ingest_pdf_path(pdf_path: Path) -> int:
    """Ingest a local PDF file into ChromaDB and return the chunk count."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    return ingest_pdf_bytes(pdf_path.read_bytes(), filename=pdf_path.name)


def ingest_pdf_bytes(data: bytes, filename: str) -> int:
    """Ingest an in-memory PDF upload into ChromaDB and return the chunk count."""
    pages = _extract_pages(data)
    return _index_pages(pages, source_name=filename)
