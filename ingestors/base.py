from __future__ import annotations

"""
ingestors/base.py — Abstract base class for all ingestors.

All ingestors (PDF, Web, YouTube) inherit from this class and implement
the ``load()`` method to return a list of LangChain Documents.
"""

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document


class BaseIngestor(ABC):
    """
    Abstract base class for document ingestors.

    Each ingestor loads documents from a specific source (PDF, web, video, etc.)
    and returns a list of LangChain Documents with appropriate metadata.
    """

    source_type: str
    """String identifier for the source type (e.g., 'pdf', 'web', 'youtube')."""

    @abstractmethod
    def load(self, *args: Any, **kwargs: Any) -> list[Document]:
        """
        Load and return documents from the source.

        Returns
        -------
        list[Document]
            List of LangChain Documents with metadata including:
            - source: identifier of the source (URL, file path, etc.)
            - source_type: type of source
            - any additional metadata specific to the ingestor
        """
        ...
