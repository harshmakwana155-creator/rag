"""Simple CLI for ingesting PDFs and querying the Gemini RAG pipeline."""

import argparse
from pathlib import Path

from app.ingest import ingest_pdf_path
from app.rag import answer_question, list_indexed_sources


def _cmd_ingest(target: Path) -> None:
    pdfs = [target] if target.is_file() else sorted(target.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found at: {target}")
        return

    for pdf in pdfs:
        count = ingest_pdf_path(pdf)
        print(f"Indexed {pdf.name}: {count} chunks")


def _cmd_ask(question: str, top_k: int) -> None:
    result = answer_question(question, top_k=top_k)
    print("\nAnswer:\n" + result.answer)
    if result.sources:
        print("\nSources:")
        for src in result.sources:
            print(f"  - {src.source} (p. {src.page})")


def _cmd_chat(top_k: int) -> None:
    print("Gemini PDF RAG chat. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        _cmd_ask(question, top_k=top_k)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini PDF RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Ingest a PDF file or directory of PDFs")
    ingest_p.add_argument("path", type=Path, help="Path to a PDF file or folder")

    ask_p = sub.add_parser("ask", help="Ask a single question")
    ask_p.add_argument("question", type=str, help="Question to ask")
    ask_p.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    chat_p = sub.add_parser("chat", help="Start an interactive Q&A session")
    chat_p.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    sub.add_parser("list", help="List indexed PDF documents")

    args = parser.parse_args()
    if args.command == "ingest":
        _cmd_ingest(args.path)
    elif args.command == "ask":
        _cmd_ask(args.question, top_k=args.top_k)
    elif args.command == "chat":
        _cmd_chat(top_k=args.top_k)
    elif args.command == "list":
        docs = list_indexed_sources()
        if not docs:
            print("No documents indexed yet.")
        for doc in docs:
            print(f"- {doc['source']} ({doc['chunks']} chunks)")


if __name__ == "__main__":
    main()
