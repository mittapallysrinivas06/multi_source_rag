from __future__ import annotations

"""
main.py — Command-line interface for the Multi-Source RAG Pipeline.

Usage examples
--------------
Ingest a PDF::

    python main.py ingest pdf --file report.pdf

Ingest a web page::

    python main.py ingest web --urls https://example.com/docs https://example.com/faq

Ingest a YouTube video::

    python main.py ingest youtube --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

Ask a question::

    python main.py query "What are the key findings?"

Ask with source filter::

    python main.py query "Summarise the video" --source-type youtube

Start the API server::

    python main.py serve --host 0.0.0.0 --port 8000
"""

import argparse
import sys

from utils.logger import get_logger

log = get_logger("cli")


# ─────────────────────────────────────────────────────────────────────────────
# Subcommand handlers
# ─────────────────────────────────────────────────────────────────────────────

def cmd_ingest_pdf(args: argparse.Namespace) -> None:
    from pipeline import MultiSourceRAGPipeline  # noqa: PLC0415

    pipe = MultiSourceRAGPipeline()
    n = pipe.ingest_pdf(args.file)
    print(f"✅  Ingested '{args.file}' → {n} chunks added to the vector store.")


def cmd_ingest_web(args: argparse.Namespace) -> None:
    from pipeline import MultiSourceRAGPipeline  # noqa: PLC0415

    pipe = MultiSourceRAGPipeline()
    n = pipe.ingest_web(args.urls)
    print(f"✅  Ingested {len(args.urls)} URL(s) → {n} chunks added to the vector store.")


def cmd_ingest_youtube(args: argparse.Namespace) -> None:
    from pipeline import MultiSourceRAGPipeline  # noqa: PLC0415

    pipe = MultiSourceRAGPipeline()
    n = pipe.ingest_youtube(args.url)
    print(f"✅  Ingested YouTube video → {n} chunks added to the vector store.")


def cmd_query(args: argparse.Namespace) -> None:
    from pipeline import MultiSourceRAGPipeline  # noqa: PLC0415

    pipe = MultiSourceRAGPipeline()
    source_filter = {"source_type": args.source_type} if args.source_type else None
    answer = pipe.query(args.question, source_filter=source_filter)

    print("\n" + "─" * 60)
    print(f"Q: {args.question}")
    print("─" * 60)
    print(f"A: {answer}")
    print("─" * 60 + "\n")

    if args.show_context:
        docs = pipe.retrieve_context(args.question, filter=source_filter)
        print(f"\n[Retrieved {len(docs)} context chunk(s)]\n")
        for i, doc in enumerate(docs, 1):
            src = doc.metadata.get("source", "unknown")
            stype = doc.metadata.get("source_type", "?")
            print(f"  [{i}] [{stype}] {src}")
            print(f"      {doc.page_content[:200]}…\n")


def cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn  # noqa: PLC0415
    except ImportError:
        print("❌  uvicorn is not installed. Run: pip install uvicorn[standard]")
        sys.exit(1)

    print(f"🚀  Starting API server at http://{args.host}:{args.port}")
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Multi-Source RAG Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── ingest ────────────────────────────────────────────────────────────────
    ingest = sub.add_parser("ingest", help="Ingest data from a source")
    ingest_sub = ingest.add_subparsers(dest="source", required=True)

    # ingest pdf
    p_pdf = ingest_sub.add_parser("pdf", help="Ingest a PDF file")
    p_pdf.add_argument("--file", required=True, help="Path to the PDF file")
    p_pdf.set_defaults(func=cmd_ingest_pdf)

    # ingest web
    p_web = ingest_sub.add_parser("web", help="Ingest web pages")
    p_web.add_argument("--urls", nargs="+", required=True, help="One or more URLs")
    p_web.set_defaults(func=cmd_ingest_web)

    # ingest youtube
    p_yt = ingest_sub.add_parser("youtube", help="Ingest a YouTube video transcript")
    p_yt.add_argument("--url", required=True, help="YouTube video URL")
    p_yt.set_defaults(func=cmd_ingest_youtube)

    # ── query ─────────────────────────────────────────────────────────────────
    p_query = sub.add_parser("query", help="Ask a question against the knowledge base")
    p_query.add_argument("question", help="Natural-language question")
    p_query.add_argument(
        "--source-type",
        choices=["pdf", "web", "youtube"],
        default=None,
        help="Restrict retrieval to a specific source type",
    )
    p_query.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunks alongside the answer",
    )
    p_query.set_defaults(func=cmd_query)

    # ── serve ─────────────────────────────────────────────────────────────────
    p_serve = sub.add_parser("serve", help="Start the FastAPI REST API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--reload", action="store_true", help="Enable hot-reload for development")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
