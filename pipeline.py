from __future__ import annotations

"""
pipeline.py — Top-level orchestrator for the Multi-Source RAG Pipeline.

This module ties together every stage shown in the architecture diagram:

  Ingestors (YouTube / PDF / Web)
    → Chunker
    → VectorStoreManager  (embed + upsert)
    → RAGRetriever        (similarity search)
    → LLM chain           (answer generation)

Quick-start
-----------
::

    from pipeline import MultiSourceRAGPipeline

    pipe = MultiSourceRAGPipeline()

    # Ingest data (once or incrementally)
    pipe.ingest_pdf("research_paper.pdf")
    pipe.ingest_web(["https://example.com/docs"])
    pipe.ingest_youtube("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    # Query
    answer = pipe.query("What is the main contribution of the paper?")
    print(answer)
"""

import os
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from config import Settings, settings as _default_settings
from core.chunker import Chunker
from core.embedder import get_embedder
from core.llm import build_rag_chain, get_llm
from core.retriever import RAGRetriever
from core.vector_store import VectorStoreManager
from ingestors.pdf_ingestor import PDFIngestor
from ingestors.web_ingestor import WebIngestor
from ingestors.youtube_ingestor import YouTubeIngestor
from utils.logger import get_logger

log = get_logger(__name__)


class MultiSourceRAGPipeline:
    """
    End-to-end RAG pipeline supporting YouTube, PDF, and web-page sources.

    Parameters
    ----------
    settings : Settings | None
        Custom settings object.  Uses the global singleton by default.
    use_reranker : bool
        Enable cross-encoder re-ranking in the retriever stage.
    use_compression : bool
        Enable contextual compression in the retriever stage.
    chunker_type : "recursive" | "semantic"
        Splitting strategy for the chunker.

    Attributes
    ----------
    vsm : VectorStoreManager
        The vector store powering similarity search.
    retriever : RAGRetriever
        The retriever wrapping the vector store.
    chain : Runnable
        The assembled LCEL RAG chain.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        use_reranker: bool = False,
        use_compression: bool = False,
        chunker_type: str = "recursive",
    ) -> None:
        self._settings = settings or _default_settings
        os.makedirs(self._settings.tmp_dir, exist_ok=True)

        log.info("Initialising MultiSourceRAGPipeline …")

        # Shared embedding model (reused across chunker, vector store, retriever)
        self._embedder = get_embedder(self._settings.embedding_provider)

        # Core components
        self.chunker = Chunker(
            splitter_type=chunker_type,
            embedding_model=self._embedder if chunker_type == "semantic" else None,
        )
        self.vsm = VectorStoreManager(
            backend=self._settings.vector_db,
            embedder=self._embedder,
        )
        self.retriever = RAGRetriever(
            vsm=self.vsm,
            use_reranker=use_reranker,
            use_compression=use_compression,
        )
        self.llm = get_llm(self._settings.llm_provider)
        self.chain = build_rag_chain(
            retriever=self.retriever.langchain_retriever,
            llm=self.llm,
        )

        # Ingestor instances (lazy-constructed on first use)
        self._pdf_ingestor: PDFIngestor | None = None
        self._web_ingestor: WebIngestor | None = None
        self._yt_ingestor: YouTubeIngestor | None = None

        log.info("Pipeline ready.")

    # ------------------------------------------------------------------
    # Ingest methods
    # ------------------------------------------------------------------

    def ingest_pdf(self, file_path: str | Path, **kwargs: Any) -> int:
        """
        Load a PDF, chunk it, and upsert into the vector store.

        Returns
        -------
        int
            Number of chunks added.
        """
        ingestor = self._pdf_ingestor or PDFIngestor()
        docs = ingestor.load(file_path, **kwargs)
        return self._process_and_store(docs)

    def ingest_web(self, urls: str | list[str], **kwargs: Any) -> int:
        """
        Fetch web pages, chunk them, and upsert into the vector store.

        Returns
        -------
        int
            Number of chunks added.
        """
        ingestor = self._web_ingestor or WebIngestor()
        docs = ingestor.load(urls, **kwargs)
        return self._process_and_store(docs)

    def ingest_youtube(self, url: str, **kwargs: Any) -> int:
        """
        Transcribe a YouTube video and upsert the transcript into the vector store.

        Returns
        -------
        int
            Number of chunks added.
        """
        ingestor = self._yt_ingestor or YouTubeIngestor()
        docs = ingestor.load(url=url, **kwargs)
        return self._process_and_store(docs)

    def ingest_documents(self, documents: list[Document]) -> int:
        """
        Directly ingest pre-loaded LangChain Documents (e.g. from a custom source).

        Returns
        -------
        int
            Number of chunks added.
        """
        return self._process_and_store(documents)

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        source_filter: dict | None = None,
    ) -> str:
        """
        Ask a question against the ingested knowledge base.

        Parameters
        ----------
        question : str
            The natural-language question.
        source_filter : dict | None
            Optional metadata filter, e.g. ``{"source_type": "pdf"}`` to restrict
            retrieval to PDF documents only.

        Returns
        -------
        str
            The LLM-generated answer grounded in retrieved context.
        """
        log.info("Query: '%s'", question[:120])

        if source_filter and hasattr(self.retriever.langchain_retriever, "search_kwargs"):
            self.retriever.langchain_retriever.search_kwargs["filter"] = source_filter  # type: ignore[attr-defined]

        answer: str = self.chain.invoke(question)
        log.info("Answer generated (%d chars)", len(answer))
        return answer

    def retrieve_context(
        self,
        question: str,
        filter: dict | None = None,
    ) -> list[Document]:
        """
        Return the raw retrieved chunks without generating an answer.
        Useful for debugging retrieval quality.
        """
        return self.retriever.retrieve(question, filter=filter)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_and_store(self, docs: list[Document]) -> int:
        if not docs:
            log.warning("No documents to process.")
            return 0
        chunks = self.chunker.split(docs)
        self.vsm.add_documents(chunks)
        return len(chunks)
