from __future__ import annotations

"""
ingestors/web_ingestor.py — Web page → text Documents pipeline.

Uses LangChain's WebBaseLoader (backed by BeautifulSoup) to fetch one or
more URLs, clean the HTML, and return plain-text Documents.

Dependencies:
    pip install langchain-community beautifulsoup4 requests
"""

from typing import Any

import requests
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document

from ingestors.base import BaseIngestor
from utils.logger import get_logger

log = get_logger(__name__)

# HTML tags whose content we keep; everything else is stripped
RELEVANT_TAGS = ["p", "h1", "h2", "h3", "h4", "h5", "li", "td", "th", "pre", "blockquote"]


class WebIngestor(BaseIngestor):
    """
    Fetch one or more web pages and return their text as Documents.

    Parameters
    ----------
    verify_ssl : bool
        Whether to verify SSL certificates (disable for internal dev environments).
    timeout : int
        HTTP request timeout in seconds.
    user_agent : str
        User-Agent header sent with every request.
    """

    source_type = "web"

    def __init__(
        self,
        verify_ssl: bool = True,
        timeout: int = 30,
        user_agent: str | None = None,
    ) -> None:
        self.verify_ssl = verify_ssl
        self.timeout = timeout

        # Some libraries (including certain LangChain loaders) may warn if the
        # USER_AGENT environment variable is missing. Ensure we always provide one.
        from os import environ

        self.user_agent = (
            user_agent
            or environ.get("USER_AGENT")
            or "MultiSourceRAG/1.0"
        )
        environ.setdefault("USER_AGENT", self.user_agent)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, urls: str | list[str], **kwargs: Any) -> list[Document]:  # type: ignore[override]
        """
        Fetch *urls* (single string or list) and return one Document per URL.

        Metadata per document:
        - ``source``      : the fetched URL
        - ``source_type`` : ``"web"``
        - ``title``       : page <title> if available
        """
        if isinstance(urls, str):
            urls = [urls]

        log.info("Fetching %d URL(s) …", len(urls))
        reachable = self._filter_reachable(urls)

        if not reachable:
            log.warning("None of the provided URLs were reachable.")
            return []

        loader = WebBaseLoader(
            web_paths=reachable,
            requests_kwargs={
                "headers": {"User-Agent": self.user_agent},
                "timeout": self.timeout,
                "verify": self.verify_ssl,
            },
            bs_kwargs={"features": "html.parser"},
        )

        raw_docs = loader.load()
        docs = []
        for doc in raw_docs:
            cleaned = self._clean_text(doc.page_content)
            if not cleaned:
                continue
            doc.page_content = cleaned
            doc.metadata.setdefault("source_type", self.source_type)
            docs.append(doc)

        log.info("Loaded %d web document(s)", len(docs))
        return docs

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _filter_reachable(self, urls: list[str]) -> list[str]:
        """Return only URLs that respond with HTTP 2xx."""
        reachable = []
        for url in urls:
            try:
                resp = requests.head(
                    url,
                    timeout=self.timeout,
                    verify=self.verify_ssl,
                    headers={"User-Agent": self.user_agent},
                    allow_redirects=True,
                )
                if resp.ok:
                    reachable.append(url)
                else:
                    log.warning("Skipping %s — HTTP %d", url, resp.status_code)
            except requests.RequestException as exc:
                log.warning("Skipping %s — %s", url, exc)
        return reachable

    @staticmethod
    def _clean_text(text: str) -> str:
        """Collapse whitespace and remove empty lines."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
