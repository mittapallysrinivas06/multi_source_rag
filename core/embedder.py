from __future__ import annotations

"""
core/embedder.py — Embedding model factory.

Supports:
  • OpenAI text-embedding-3-small / text-embedding-3-large  (cloud)
  • HuggingFace sentence-transformers                        (local, free)

Usage:
    from core.embedder import get_embedder
    embedder = get_embedder()          # uses settings.embedding_provider
    embedder = get_embedder("openai")  # force OpenAI
    embedder = get_embedder("huggingface")  # force local

Dependencies:
    pip install langchain-openai langchain-huggingface sentence-transformers
"""
import os

from typing import Literal

from langchain_core.embeddings import Embeddings

from config import settings
from utils.logger import get_logger

log = get_logger(__name__)

EmbeddingProvider = Literal["openai", "huggingface"]


def get_embedder(
    provider: EmbeddingProvider | None = None,
    **kwargs: object,
) -> Embeddings:
    """
    Return a LangChain-compatible Embeddings instance.

    Parameters
    ----------
    provider : "openai" | "huggingface" | None
        If ``None``, falls back to ``settings.embedding_provider``.
    **kwargs
        Extra kwargs forwarded to the underlying embedding constructor.

    Returns
    -------
    Embeddings
        A concrete LangChain Embeddings object.

    Raises
    ------
    ValueError
        If an unknown provider is specified.
    """
    resolved = provider or settings.embedding_provider

    if resolved == "openai":
        return _openai_embedder(**kwargs)
    if resolved == "huggingface":
        return _hf_embedder(**kwargs)

    raise ValueError(
        f"Unknown embedding provider '{resolved}'. "
        "Choose 'openai' or 'huggingface'."
    )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------


def _openai_embedder(**kwargs: object) -> Embeddings:
    """
    OpenAI text-embedding-3-small (default) or text-embedding-3-large.

    Set ``OPENAI_API_KEY`` in the environment or .env file.
    """
    try:
        from langchain_openai import OpenAIEmbeddings  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Install: pip install langchain-openai") from exc

    cfg = settings.openai
    log.info("Using OpenAI embeddings model '%s'", cfg.embedding_model)
    # return OpenAIEmbeddings(
    #     model=cfg.embedding_model,
    #     api_key=cfg.api_key,
    #     **kwargs,  # type: ignore[arg-type]
    # )

    return OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base=os.getenv("OPENROUTER_BASE_URL"),
    model="text-embedding-3-small", # Or any model on OpenRouter
    default_headers={
        "HTTP-Referer": os.getenv("APP_URL"),
        "X-Title": os.getenv("APP_NAME"),
    },
    **kwargs,  # type: ignore[arg-type])
    )

def _hf_embedder(**kwargs: object) -> Embeddings:
    """
    Local HuggingFace sentence-transformers embedding model.
    No API key required — runs entirely on the local machine.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Install: pip install langchain-huggingface sentence-transformers"
        ) from exc

    cfg = settings.huggingface
    log.info("Using HuggingFace embeddings model '%s' on '%s'", cfg.embedding_model, cfg.device)
    return HuggingFaceEmbeddings(
        model_name=cfg.embedding_model,
        model_kwargs={"device": cfg.device},
        encode_kwargs={"normalize_embeddings": True},
        **kwargs,  # type: ignore[arg-type]
    )
