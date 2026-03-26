from __future__ import annotations

"""
api.py — FastAPI REST API for the Multi-Source RAG Pipeline.

Endpoints
---------
POST /ingest/pdf     — Upload and ingest a PDF file
POST /ingest/web     — Ingest one or more web URLs
POST /ingest/youtube — Ingest a YouTube video transcript
POST /query          — Ask a question and get an LLM answer
GET  /health         — Health check

Start the server
----------------
::

    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Dependencies:
    pip install fastapi uvicorn python-multipart
"""

import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl

from pipeline import MultiSourceRAGPipeline
from utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# App + lifespan
# ---------------------------------------------------------------------------

_pipeline: MultiSourceRAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the pipeline once at startup; clean up at shutdown."""
    global _pipeline
    log.info("Starting up — initialising RAG pipeline …")
    _pipeline = MultiSourceRAGPipeline(
        use_reranker=os.getenv("USE_RERANKER", "false").lower() == "true",
        use_compression=os.getenv("USE_COMPRESSION", "false").lower() == "true",
    )
    yield
    log.info("Shutting down.")


app = FastAPI(
    title="Multi-Source RAG API",
    description=(
        "Production-ready Retrieval-Augmented Generation pipeline "
        "supporting YouTube, PDF, and web sources."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class WebIngestRequest(BaseModel):
    urls: list[str]


class YouTubeIngestRequest(BaseModel):
    url: str


class QueryRequest(BaseModel):
    question: str
    source_type: Optional[str] = None  # "pdf" | "web" | "youtube" | None (all)


class IngestResponse(BaseModel):
    status: str
    chunks_added: int


class QueryResponse(BaseModel):
    question: str
    answer: str


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _get_pipeline() -> MultiSourceRAGPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised yet.")
    return _pipeline


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", pipeline_ready=_pipeline is not None)


@app.post("/ingest/pdf", response_model=IngestResponse, tags=["Ingest"])
async def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    """
    Upload a PDF file and ingest it into the vector store.

    Accepts multipart/form-data with a single ``file`` field.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are accepted.")

    pipe = _get_pipeline()

    # Save upload to a temp file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        chunks = pipe.ingest_pdf(tmp_path)
    except Exception as exc:
        log.exception("PDF ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        os.unlink(tmp_path)

    return IngestResponse(status="success", chunks_added=chunks)


@app.post("/ingest/web", response_model=IngestResponse, tags=["Ingest"])
async def ingest_web(request: WebIngestRequest) -> IngestResponse:
    """Fetch and ingest one or more web pages by URL."""
    pipe = _get_pipeline()
    try:
        chunks = pipe.ingest_web(request.urls)
    except Exception as exc:
        log.exception("Web ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IngestResponse(status="success", chunks_added=chunks)


@app.post("/ingest/youtube", response_model=IngestResponse, tags=["Ingest"])
async def ingest_youtube(request: YouTubeIngestRequest) -> IngestResponse:
    """Download, transcribe, and ingest a YouTube video by URL."""
    pipe = _get_pipeline()
    try:
        chunks = pipe.ingest_youtube(request.url)
    except Exception as exc:
        log.exception("YouTube ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return IngestResponse(status="success", chunks_added=chunks)


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest) -> QueryResponse:
    """
    Ask a natural-language question.

    Optionally filter retrieval to a specific source type:
    ``"pdf"``, ``"web"``, or ``"youtube"``.
    """
    pipe = _get_pipeline()
    source_filter = (
        {"source_type": request.source_type} if request.source_type else None
    )
    try:
        answer = pipe.query(request.question, source_filter=source_filter)
    except Exception as exc:
        log.exception("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return QueryResponse(question=request.question, answer=answer)
