from __future__ import annotations

"""
core/retriever.py — LangChain Retriever wrapper with optional re-ranking.

The Retriever sits between the VectorStoreManager and the LLM.  It converts
a raw natural-language *query* into a ranked list of Document chunks.

Optional features:
  • Metadata filtering  — restrict search to a specific source_type / source
  • Contextual compression — trim retrieved chunks to the most relevant passages
  • Cross-encoder re-ranking — re-order results by a dedicated relevance model

Dependencies:
    pip install langchain sentence-transformers
    pip install flashrank  # for local re-ranking (no API key needed)
"""

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from config import settings
from core.vector_store import VectorStoreManager
from utils.logger import get_logger

log = get_logger(__name__)


class RAGRetriever:
    """
    High-level retriever wrapping a VectorStoreManager.

    Parameters
    ----------
    vsm : VectorStoreManager
        An initialised vector-store manager (must already contain documents).
    use_reranker : bool
        DEPRECATED: Not available in LangChain 0.3.0+. Parameter is ignored.
    use_compression : bool
        DEPRECATED: Not available in LangChain 0.3.0+. Parameter is ignored.
    
    Note
    ----
    Advanced functionality like contextual compression and re-ranking require
    APIs that have changed significantly in LangChain 0.3.0+. These features
    are currently disabled. The retriever returns base vector search results.
    """

    def __init__(
        self,
        vsm: VectorStoreManager,
        use_reranker: bool = False,
        use_compression: bool = False,
    ) -> None:
        self.vsm = vsm
        self.use_reranker = use_reranker
        self.use_compression = use_compression

        self._base_retriever = self._build_base_retriever()
        self._retriever = self._wrap_retriever(self._base_retriever)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        filter: dict | None = None,
    ) -> list[Document]:
        """
        Retrieve the most relevant documents for *query*.

        Parameters
        ----------
        query : str
            The user question.
        filter : dict | None
            Metadata filter forwarded to the vector store (e.g.
            ``{"source_type": "pdf"}`` to restrict to PDF documents).

        Returns
        -------
        list[Document]
            Ranked list of relevant chunks.
        """
        log.info("Retrieving context for query: '%s'", query[:100])

        if filter and hasattr(self._retriever, "search_kwargs"):
            self._retriever.search_kwargs["filter"] = filter  # type: ignore[attr-defined]

        docs = self._retriever.invoke(query)
        log.info("Retrieved %d chunk(s)", len(docs))
        
        # Log details for each retrieved chunk
        for idx, doc in enumerate(docs, 1):
            content_preview = doc.page_content[:150].replace("\n", " ")
            log.info(
                "Retrieved Chunk [%d/%d] | Size: %d chars | Source: %s | Preview: %s...",
                idx,
                len(docs),
                len(doc.page_content),
                doc.metadata.get("source", "unknown"),
                content_preview,
            )
        
        return docs

    @property
    def langchain_retriever(self) -> BaseRetriever:
        """Return the raw LangChain BaseRetriever for use in chains."""
        return self._retriever

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_base_retriever(self) -> BaseRetriever:
        cfg = settings.retrieval
        return self.vsm.store.as_retriever(
            search_type=cfg.search_type,
            search_kwargs={"k": cfg.top_k},
        )

    def _wrap_retriever(self, base: BaseRetriever) -> BaseRetriever:
        """
        Wrap the base retriever.
        
        Note: Advanced compression and re-ranking features are not available
        in LangChain 0.3.0+. These APIs have changed significantly. 
        For now, returning the base retriever directly.
        """
        # TODO: Implement custom compression/reranking if needed
        # for LangChain 0.3.0+ architecture
        return base

    def _add_compression(self, base: BaseRetriever) -> BaseRetriever:
        """
        DEPRECATED: Contextual compression APIs changed in LangChain 0.3.0+.
        ContextualCompressionRetriever and DocumentCompressorPipeline are no longer available.
        Returning base retriever without compression.
        """
        log.warning(
            "Contextual compression not available in LangChain 0.3.0+. "
            "Please upgrade or implement custom compression if needed."
        )
        return base

    @staticmethod
    def _add_reranker(base: BaseRetriever) -> BaseRetriever:
        """
        DEPRECATED: Re-ranking APIs changed in LangChain 0.3.0+.
        ContextualCompressionRetriever is no longer available.
        Returning base retriever without re-ranking.
        """
        log.warning(
            "Re-ranking not available in LangChain 0.3.0+ without ContextualCompressionRetriever. "
            "Please upgrade or implement custom re-ranking if needed."
        )
        return base
