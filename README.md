# Gemini PDF RAG

A Retrieval-Augmented Generation (RAG) web app and CLI built with **Python**, **FastAPI**, **ChromaDB**, **BM25**, and the **Google GenAI SDK**.

## Features

- **Web UI** (`GET /`):
  - Drag-and-drop & multi-PDF upload
  - Multi-turn chat with conversation history for follow-up questions
  - Expandable source excerpts (click any citation to inspect the exact PDF chunk)
  - Light / Dark theme toggle
- **Hybrid Search**: Combines **ChromaDB** semantic vector search with **BM25** keyword matching using **Reciprocal Rank Fusion (RRF)**.
- **Scanned PDF Support (Vision OCR)**: Automatically falls back to **Gemini multimodal** (`pymupdf` page rendering) when a PDF page lacks selectable text.
- **Upload Validation & Docker**: Configurable max upload size (`MAX_UPLOAD_MB=20`) and a production-ready `Dockerfile`.
- **CLI**: Ingest PDFs, list indexed documents, ask one-off questions, or chat in the terminal.

## Project Structure

```text
gemini-rag/
├── app/
│   ├── __init__.py
│   ├── api.py             # FastAPI server & REST endpoints
│   ├── clients.py         # Shared Gemini & ChromaDB clients
│   ├── config.py          # Environment settings (.env)
│   ├── ingest.py          # PDF extraction, Vision OCR, chunking & indexing
│   ├── rag.py             # Hybrid retrieval (Vector + BM25 + RRF) & chat
│   └── static/index.html  # Single-page web UI
├── tests/
│   └── test_rag.py        # Unit tests
├── cli.py                 # Optional CLI
├── Dockerfile
├── .dockerignore
├── .env.example
└── requirements.txt
```

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # or .venv\Scripts\activate.bat in cmd.exe
pip install -r requirements.txt
copy .env.example .env
```

Add your Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)) to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

## Run the Web App

```powershell
uvicorn app.api:app --reload
```

Open **http://127.0.0.1:8000** for the web UI, or **http://127.0.0.1:8000/docs** for the interactive Swagger API docs.

## CLI Usage

```powershell
# Ingest a single PDF or a folder of PDFs
python cli.py ingest .\docs\sample.pdf

# List indexed documents
python cli.py list

# Ask a question
python cli.py ask "What are the key findings?"

# Interactive chat
python cli.py chat
```

## Docker

```powershell
docker build -t gemini-pdf-rag .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_api_key -v chroma_data:/app/data/chroma gemini-pdf-rag
```

## Tests

```powershell
pytest
```
