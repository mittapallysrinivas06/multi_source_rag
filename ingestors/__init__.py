"""
ingestors — Document loading modules for the Multi-Source RAG Pipeline.

This package contains ingestors for different document sources:
  - PDFIngestor: Load and parse PDF files
  - WebIngestor: Fetch and parse web pages
  - YouTubeIngestor: Transcribe YouTube videos

Each ingestor returns a list of LangChain Documents with appropriate metadata.
"""

from ingestors.base import BaseIngestor
from ingestors.pdf_ingestor import PDFIngestor
from ingestors.web_ingestor import WebIngestor
from ingestors.youtube_ingestor import YouTubeIngestor

__all__ = [
    "BaseIngestor",
    "PDFIngestor",
    "WebIngestor",
    "YouTubeIngestor",
]
