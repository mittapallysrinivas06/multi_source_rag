from __future__ import annotations

"""
core/chunker.py — Document splitting / chunking stage.

Converts large Documents (from ingestors) into smaller chunks suitable for
embedding.  Supports:

  • RecursiveCharacterTextSplitter  (default, best for prose)
  • SemanticChunker                 (embedding-aware boundaries)

Each output chunk inherits the parent's metadata plus a ``chunk_index``
and ``chunk_total`` counter.

Dependencies:
    pip install langchain langchain-experimental
"""

from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)

SplitterType = Literal["recursive", "semantic"]


class Chunker:
    """
    Split Documents into fixed-size overlapping text chunks.

    Parameters
    ----------
    chunk_size : int
        Maximum number of characters per chunk.
    chunk_overlap : int
        Number of characters to overlap between consecutive chunks.
    splitter_type : "recursive" | "semantic"
        ``"recursive"`` — fast, deterministic, character-based splitting.
        ``"semantic"``  — slow but semantically coherent (requires embeddings).
    embedding_model : optional
        A LangChain Embeddings object required when ``splitter_type="semantic"``.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        splitter_type: SplitterType = "recursive",
        embedding_model: object | None = None,
    ) -> None:
        cfg = settings.chunking
        self.chunk_size = chunk_size or cfg.chunk_size
        self.chunk_overlap = chunk_overlap or cfg.chunk_overlap
        self.splitter_type = splitter_type
        self.embedding_model = embedding_model

        self._splitter = self._build_splitter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split(self, documents: list[Document]) -> list[Document]:
        """
        Split *documents* into chunks.

        Returns
        -------
        list[Document]
            Chunks with inherited metadata + ``chunk_index`` / ``chunk_total``.
        """
        if not documents:
            return []

        log.info(
            "Chunking %d document(s) [size=%d, overlap=%d, type=%s]",
            len(documents),
            self.chunk_size,
            self.chunk_overlap,
            self.splitter_type,
        )

        all_chunks: list[Document] = []
        for doc in documents:
            chunks = self._splitter.split_documents([doc])
            total = len(chunks)
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["chunk_total"] = total
                content_preview = chunk.page_content[:100].replace("\n", " ")
                log.info(
                    "Chunk [%d/%d] | Size: %d chars | Preview: %s... | Metadata: %s",
                    idx + 1,
                    total,
                    len(chunk.page_content),
                    content_preview,
                    chunk.metadata,
                )
            all_chunks.extend(chunks)
        
        log.info("Produced %d chunks from %d document(s)", len(all_chunks), len(documents))
        return all_chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_splitter(self) -> RecursiveCharacterTextSplitter:
        if self.splitter_type == "semantic":
            return self._build_semantic_splitter()
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=settings.chunking.separators,
            length_function=len,
            is_separator_regex=False,
        )

    def _build_semantic_splitter(self) -> RecursiveCharacterTextSplitter:
        """
        Attempt to build a SemanticChunker; fall back to recursive if the
        langchain_experimental package or an embedding model is unavailable.
        """
        if self.embedding_model is None:
            log.warning(
                "SemanticChunker requires an embedding model; "
                "falling back to RecursiveCharacterTextSplitter."
            )
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        try:
            from langchain_experimental.text_splitter import SemanticChunker  # noqa: PLC0415

            return SemanticChunker(  # type: ignore[return-value]
                embeddings=self.embedding_model,
                breakpoint_threshold_type="percentile",
            )
        except ImportError:
            log.warning(
                "langchain_experimental not installed; "
                "falling back to RecursiveCharacterTextSplitter. "
                "Install with: pip install langchain-experimental"
            )
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
