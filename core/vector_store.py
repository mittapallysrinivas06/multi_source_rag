from __future__ import annotations

"""
core/vector_store.py — Vector database factory and manager.

Supported backends:
  • ChromaDB  — local persistent store, zero infra required
  • Pinecone  — managed cloud vector DB for production scale

Usage:
    from core.vector_store import VectorStoreManager
    vsm = VectorStoreManager()          # uses settings.vector_db
    vsm.add_documents(chunks)
    results = vsm.similarity_search("query text", k=5)

Dependencies:
    pip install langchain-chroma chromadb        # for Chroma
    pip install langchain-pinecone pinecone-client  # for Pinecone
"""

from typing import Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from config import settings
from core.embedder import get_embedder
from utils.logger import get_logger

log = get_logger(__name__)

VectorDBBackend = Literal["chroma", "pinecone"]


class VectorStoreManager:
    """
    Thin wrapper around a LangChain VectorStore that provides a consistent
    interface regardless of the chosen backend.

    Parameters
    ----------
    backend : "chroma" | "pinecone" | None
        Vector DB to use.  Defaults to ``settings.vector_db``.
    embedder : Embeddings | None
        Embedding model to use.  Defaults to ``get_embedder()``.
    """

    def __init__(
        self,
        backend: VectorDBBackend | None = None,
        embedder: Embeddings | None = None,
    ) -> None:
        self.backend: VectorDBBackend = backend or settings.vector_db  # type: ignore[assignment]
        self.embedder: Embeddings = embedder or get_embedder()
        self._store: VectorStore = self._build_store()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[Document], batch_size: int = 100) -> None:
        """
        Embed and upsert *documents* into the vector store.

        Parameters
        ----------
        documents : list[Document]
            Chunks produced by the Chunker.
        batch_size : int
            Number of documents embedded per API call (avoids rate-limit errors).
        """
        if not documents:
            log.warning("add_documents called with empty list — nothing to do.")
            return

        log.info("Upserting %d chunks into %s …", len(documents), self.backend)
        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            self._store.add_documents(batch)
            log.debug("Upserted batch %d/%d", i // batch_size + 1, -(-len(documents) // batch_size))

        log.info("Done upserting %d chunks.", len(documents))

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
        score_threshold: float | None = None,
        filter: dict | None = None,
    ) -> list[Document]:
        """
        Retrieve the top-*k* most similar chunks to *query*.

        Parameters
        ----------
        query : str
            Natural-language question / query string.
        k : int
            Number of results to return.  Defaults to ``settings.retrieval.top_k``.
        score_threshold : float
            Minimum similarity score (0–1). Chunks below this are discarded.
        filter : dict
            Metadata filter dict (backend-specific syntax).

        Returns
        -------
        list[Document]
            Chunks ranked by semantic similarity, highest first.
        """
        cfg = settings.retrieval
        k = k or cfg.top_k
        score_threshold = score_threshold if score_threshold is not None else cfg.score_threshold

        search_kwargs: dict = {"k": k}
        if filter:
            search_kwargs["filter"] = filter

        if cfg.search_type == "mmr":
            return self._store.max_marginal_relevance_search(query, **search_kwargs)

        # Similarity with optional score filter
        results_with_scores = self._store.similarity_search_with_score(query, **search_kwargs)
        filtered = [
            doc
            for doc, score in results_with_scores
            if score >= score_threshold
        ]
        log.debug(
            "similarity_search: %d/%d results passed score threshold %.2f",
            len(filtered),
            len(results_with_scores),
            score_threshold,
        )
        return filtered

    @property
    def store(self) -> VectorStore:
        """Direct access to the underlying LangChain VectorStore."""
        return self._store

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_store(self) -> VectorStore:
        if self.backend == "chroma":
            return self._build_chroma()
        if self.backend == "pinecone":
            return self._build_pinecone()
        raise ValueError(f"Unknown vector DB backend: '{self.backend}'")

    def _build_chroma(self) -> VectorStore:
        try:
            from langchain_chroma import Chroma  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("Install: pip install langchain-chroma chromadb") from exc

        cfg = settings.chromadb
        log.info(
            "Connecting to ChromaDB [collection='%s', persist='%s']",
            cfg.collection_name,
            cfg.persist_dir,
        )
        return Chroma(
            collection_name=cfg.collection_name,
            embedding_function=self.embedder,
            persist_directory=cfg.persist_dir,
        )

    def _build_pinecone(self) -> VectorStore:
        try:
            from langchain_pinecone import PineconeVectorStore  # noqa: PLC0415
            from pinecone import Pinecone, ServerlessSpec  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "Install: pip install langchain-pinecone pinecone-client"
            ) from exc

        cfg = settings.pinecone
        log.info("Connecting to Pinecone index '%s'", cfg.index_name)
        pc = Pinecone(api_key=cfg.api_key)

        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if cfg.index_name not in existing_indexes:
            log.info("Creating Pinecone index '%s' (dim=%d)", cfg.index_name, cfg.dimension)
            pc.create_index(
                name=cfg.index_name,
                dimension=cfg.dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=cfg.environment),
            )

        return PineconeVectorStore(
            index_name=cfg.index_name,
            embedding=self.embedder,
        )
