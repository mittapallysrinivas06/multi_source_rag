from __future__ import annotations

"""
ingestors/pdf_ingestor.py — PDF → text Documents pipeline.

Supports:
  • Standard PDFs via PyMuPDF (fitz)
  • Scanned PDFs with fallback OCR via pytesseract
  • Multi-page → one Document per page

Dependencies:
    pip install pymupdf langchain-community pytesseract pillow
    # For OCR support also install the Tesseract binary:
    #   Ubuntu:  sudo apt install tesseract-ocr
    #   macOS:   brew install tesseract
"""

import os
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ingestors.base import BaseIngestor
from utils.logger import get_logger

log = get_logger(__name__)


class PDFIngestor(BaseIngestor):
    """
    Load a PDF file and return one LangChain Document per page.

    Parameters
    ----------
    ocr_fallback : bool
        When ``True``, pages with < *ocr_threshold* characters are re-processed
        via pytesseract OCR.  Requires the ``tesseract`` binary on PATH.
    ocr_threshold : int
        Minimum character count to consider a page "text-bearing".
    """

    source_type = "pdf"

    def __init__(self, ocr_fallback: bool = True, ocr_threshold: int = 50) -> None:
        self.ocr_fallback = ocr_fallback
        self.ocr_threshold = ocr_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, file_path: str | Path, **kwargs: Any) -> list[Document]:  # type: ignore[override]
        """
        Parse *file_path* and return one Document per page.

        Metadata per document:
        - ``source``       : absolute path to the PDF
        - ``source_type``  : ``"pdf"``
        - ``page``         : 1-based page number
        - ``total_pages``  : total page count
        - ``ocr``          : ``True`` if the page was processed via OCR
        """
        file_path = Path(file_path).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        log.info("Loading PDF '%s'", file_path.name)

        try:
            import fitz  # PyMuPDF  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("Install PyMuPDF: pip install pymupdf") from exc

        docs: list[Document] = []
        pdf = fitz.open(str(file_path))
        total_pages = len(pdf)

        for page_num in range(total_pages):
            page = pdf[page_num]
            text = page.get_text("text").strip()
            used_ocr = False

            if self.ocr_fallback and len(text) < self.ocr_threshold:
                log.debug("Page %d has sparse text; falling back to OCR", page_num + 1)
                text = self._ocr_page(page)
                used_ocr = True

            if not text:
                log.warning("Page %d is empty — skipping", page_num + 1)
                continue

            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(file_path),
                        "source_type": self.source_type,
                        "page": page_num + 1,
                        "total_pages": total_pages,
                        "ocr": used_ocr,
                        "filename": file_path.name,
                    },
                )
            )

        pdf.close()
        log.info("Loaded %d pages from '%s'", len(docs), file_path.name)
        return docs

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ocr_page(page: Any) -> str:  # type: ignore[type-arg]
        """Render the page as an image and run Tesseract OCR on it."""
        try:
            import pytesseract  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415
            import io  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "OCR requires: pip install pytesseract pillow "
                "and the 'tesseract' binary on PATH."
            ) from exc

        mat = page.get_pixmap(dpi=300)
        img_data = mat.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        return pytesseract.image_to_string(image).strip()
