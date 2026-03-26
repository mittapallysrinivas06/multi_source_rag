from __future__ import annotations

"""
config.py — Centralised configuration for the Multi-Source RAG Pipeline.

All settings are loaded from environment variables with sensible defaults.
Override by creating a `.env` file in the project root.
"""

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# LLM / Embedding Provider
# ---------------------------------------------------------------------------

@dataclass
class OpenAIConfig:
    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    chat_model: str = field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o"))
    embedding_model: str = field(default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_dim: int = 1536
    temperature: float = 0.0
    max_tokens: int = 2048


@dataclass
class HuggingFaceConfig:
    """Used for local / open-source embeddings and ASR (Whisper)."""
    asr_model: str = field(default_factory=lambda: os.getenv("HF_ASR_MODEL", "openai/whisper-base"))
    embedding_model: str = field(default_factory=lambda: os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    device: str = field(default_factory=lambda: os.getenv("HF_DEVICE", "cpu"))


# ---------------------------------------------------------------------------
# Vector Database
# ---------------------------------------------------------------------------

@dataclass
class ChromaDBConfig:
    persist_dir: str = field(default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"))
    collection_name: str = field(default_factory=lambda: os.getenv("CHROMA_COLLECTION", "multi_source_rag"))


@dataclass
class PineconeConfig:
    api_key: str = field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))
    environment: str = field(default_factory=lambda: os.getenv("PINECONE_ENV", "us-east-1-aws"))
    index_name: str = field(default_factory=lambda: os.getenv("PINECONE_INDEX", "multi-source-rag"))
    dimension: int = 1536


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

@dataclass
class ChunkingConfig:
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "64"))
    separators: list[str] = field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    score_threshold: float = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.0"))
    search_type: Literal["similarity", "mmr"] = os.getenv("RETRIEVAL_SEARCH_TYPE", "similarity")  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Root Settings
# ---------------------------------------------------------------------------

@dataclass
class Settings:
    embedding_provider: Literal["openai", "huggingface"] = os.getenv("EMBEDDING_PROVIDER", "openai")  # type: ignore[assignment]
    vector_db: Literal["chroma", "pinecone"] = os.getenv("VECTOR_DB", "chroma")  # type: ignore[assignment]
    llm_provider: Literal["openai", "ollama"] = os.getenv("LLM_PROVIDER", "openai")  # type: ignore[assignment]
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    tmp_dir: str = os.getenv("TMP_DIR", "/tmp/rag_tmp")

    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    huggingface: HuggingFaceConfig = field(default_factory=HuggingFaceConfig)
    chromadb: ChromaDBConfig = field(default_factory=ChromaDBConfig)
    pinecone: PineconeConfig = field(default_factory=PineconeConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)


# Singleton instance imported across the project
settings = Settings()
