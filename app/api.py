"""FastAPI server exposing PDF ingestion, querying, and document management."""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.ingest import ingest_pdf_bytes
from app.rag import ChatTurn, RAGResponse, answer_question, delete_source, list_indexed_sources

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(
    title="Gemini PDF RAG API",
    description="Retrieval-Augmented Generation over PDFs using Gemini and ChromaDB.",
    version="0.1.0",
)


class QueryRequest(BaseModel):
    """Request body for /query."""

    question: str = Field(..., min_length=1, description="Question to ask the indexed PDFs.")
    top_k: int = Field(default=settings.top_k, ge=1, le=20)
    history: list[ChatTurn] = Field(default_factory=list, description="Prior conversation turns.")


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    """Serve the simple PDF upload and Q&A web UI."""
    return FileResponse(STATIC_INDEX)


@app.get("/health")
def health() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}


async def _read_pdf_upload(file: UploadFile) -> bytes:
    """Validate an uploaded PDF file and enforce the configured size limit."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file '{file.filename}': only .pdf files are supported.",
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{file.filename}' is empty.")
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File '{file.filename}' exceeds the {settings.max_upload_mb} MB upload limit.",
        )
    return data


@app.post("/ingest")
async def ingest_endpoint(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Upload and index a PDF file into ChromaDB."""
    data = await _read_pdf_upload(file)

    try:
        chunks = ingest_pdf_bytes(data, filename=file.filename or "upload.pdf")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {"filename": file.filename or "upload.pdf", "chunks_indexed": chunks}


@app.post("/ingest-batch")
async def ingest_batch_endpoint(files: list[UploadFile] = File(...)) -> dict[str, object]:
    """Upload and index multiple PDF files into ChromaDB."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    results: list[dict[str, str | int]] = []
    total_chunks = 0

    for file in files:
        data = await _read_pdf_upload(file)
        filename = file.filename or "upload.pdf"

        try:
            chunks = ingest_pdf_bytes(data, filename=filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        results.append({"filename": filename, "chunks_indexed": chunks})
        total_chunks += chunks

    return {"results": results, "total_chunks": total_chunks}


@app.post("/query", response_model=RAGResponse)
def query_endpoint(req: QueryRequest) -> RAGResponse:
    """Answer a question using indexed PDF chunks and Gemini."""
    try:
        return answer_question(req.question, top_k=req.top_k, history=req.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/documents")
def documents_endpoint() -> dict[str, list[dict[str, str | int]]]:
    """List all indexed PDF documents and their chunk counts."""
    return {"documents": list_indexed_sources()}


@app.delete("/documents/{source_name}")
def delete_document_endpoint(source_name: str) -> dict[str, str | int]:
    """Remove all chunks for a given PDF filename."""
    deleted = delete_source(source_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{source_name}' not found.")
    return {"source": source_name, "chunks_deleted": deleted}
