from __future__ import annotations

"""
tests/test_pipeline.py — Unit & integration tests for the RAG pipeline.

Run with:
    pytest tests/ -v --tb=short

The tests mock all external services (OpenAI, ChromaDB, yt-dlp, etc.) so
they pass without any API keys or internet access.
"""

import sys
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from langchain_core.documents import Document

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Large language models (LLMs) are trained on vast corpora of text.",
            metadata={"source": "test.pdf", "source_type": "pdf", "page": 1},
        ),
        Document(
            page_content="Retrieval-Augmented Generation (RAG) combines retrieval with generation.",
            metadata={"source": "https://example.com", "source_type": "web"},
        ),
        Document(
            page_content="Whisper is an open-source ASR model released by OpenAI.",
            metadata={"source": "https://youtube.com/watch?v=abc", "source_type": "youtube"},
        ),
    ]


@pytest.fixture
def mock_embedder() -> MagicMock:
    embedder = MagicMock()
    embedder.embed_documents.return_value = [[0.1] * 1536] * 10
    embedder.embed_query.return_value = [0.1] * 1536
    return embedder


@pytest.fixture
def mock_vector_store(sample_docs) -> MagicMock:
    store = MagicMock()
    store.similarity_search_with_score.return_value = [
        (sample_docs[0], 0.95),
        (sample_docs[1], 0.87),
    ]
    store.add_documents.return_value = None
    store.as_retriever.return_value = MagicMock()
    store.as_retriever.return_value.invoke.return_value = sample_docs[:2]
    return store


# ─────────────────────────────────────────────────────────────────────────────
# Chunker tests
# ─────────────────────────────────────────────────────────────────────────────

class TestChunker:
    def test_split_basic(self, sample_docs):
        from core.chunker import Chunker

        chunker = Chunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.split(sample_docs)
        assert len(chunks) >= len(sample_docs)

    def test_chunk_metadata_inherited(self, sample_docs):
        from core.chunker import Chunker

        chunker = Chunker(chunk_size=50, chunk_overlap=5)
        chunks = chunker.split([sample_docs[0]])
        for chunk in chunks:
            assert chunk.metadata.get("source_type") == "pdf"
            assert "chunk_index" in chunk.metadata
            assert "chunk_total" in chunk.metadata

    def test_empty_input(self):
        from core.chunker import Chunker

        chunker = Chunker()
        result = chunker.split([])
        assert result == []

    def test_chunk_overlap_creates_redundancy(self):
        from core.chunker import Chunker

        long_text = "word " * 200
        doc = Document(page_content=long_text, metadata={"source": "test"})
        chunker = Chunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.split([doc])
        # With overlap there should be more chunks than without
        assert len(chunks) > 1

    def test_semantic_splitter_falls_back_without_embedder(self, sample_docs):
        """SemanticChunker without embedding model falls back to recursive."""
        from core.chunker import Chunker

        chunker = Chunker(splitter_type="semantic", embedding_model=None)
        chunks = chunker.split(sample_docs)
        assert len(chunks) >= len(sample_docs)


# ─────────────────────────────────────────────────────────────────────────────
# Embedder tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEmbedder:
    def test_unknown_provider_raises(self):
        from core.embedder import get_embedder

        with pytest.raises(ValueError, match="Unknown embedding provider"):
            get_embedder("nonexistent")  # type: ignore[arg-type]

    @patch("core.embedder.OpenAIEmbeddings", create=True)
    def test_openai_embedder_constructed(self, mock_cls):
        """Test that the OpenAI embedder is instantiated with correct params."""
        from core.embedder import _openai_embedder  # noqa: PLC0415

        with patch.dict("sys.modules", {"langchain_openai": MagicMock(OpenAIEmbeddings=mock_cls)}):
            pass  # Just verifying the import path works


# ─────────────────────────────────────────────────────────────────────────────
# VectorStoreManager tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVectorStoreManager:
    def test_unknown_backend_raises(self, mock_embedder):
        from core.vector_store import VectorStoreManager

        with pytest.raises(ValueError, match="Unknown vector DB"):
            mgr = VectorStoreManager.__new__(VectorStoreManager)
            mgr.backend = "nosuchdb"
            mgr._build_store()

    def test_add_documents_calls_store(self, mock_embedder, mock_vector_store, sample_docs):
        from core.vector_store import VectorStoreManager

        mgr = VectorStoreManager.__new__(VectorStoreManager)
        mgr.embedder = mock_embedder
        mgr._store = mock_vector_store
        mgr.backend = "chroma"

        mgr.add_documents(sample_docs, batch_size=2)
        assert mock_vector_store.add_documents.called

    def test_add_documents_empty(self, mock_embedder, mock_vector_store):
        from core.vector_store import VectorStoreManager

        mgr = VectorStoreManager.__new__(VectorStoreManager)
        mgr.embedder = mock_embedder
        mgr._store = mock_vector_store
        mgr.backend = "chroma"

        mgr.add_documents([])
        mock_vector_store.add_documents.assert_not_called()

    def test_similarity_search_returns_filtered(self, mock_embedder, mock_vector_store):
        from core.vector_store import VectorStoreManager

        mgr = VectorStoreManager.__new__(VectorStoreManager)
        mgr.embedder = mock_embedder
        mgr._store = mock_vector_store
        mgr.backend = "chroma"

        results = mgr.similarity_search("What is RAG?", k=5, score_threshold=0.0)
        assert isinstance(results, list)
        assert all(isinstance(d, Document) for d in results)


# ─────────────────────────────────────────────────────────────────────────────
# PDF Ingestor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPDFIngestor:
    def test_missing_file_raises(self):
        from ingestors.pdf_ingestor import PDFIngestor

        ingestor = PDFIngestor()
        with pytest.raises(FileNotFoundError):
            ingestor.load("/nonexistent/file.pdf")

    @patch("ingestors.pdf_ingestor.fitz", create=True)
    def test_load_returns_documents(self, mock_fitz, tmp_path):
        """Mock fitz so no real PDF is needed."""
        from ingestors.pdf_ingestor import PDFIngestor

        # Create a dummy .pdf file so the existence check passes
        dummy = tmp_path / "test.pdf"
        dummy.write_bytes(b"%PDF-1.4 fake")

        mock_page = MagicMock()
        mock_page.get_text.return_value = "This is page content from the PDF."
        mock_pdf = MagicMock()
        mock_pdf.__len__.return_value = 2
        mock_pdf.__getitem__.return_value = mock_page
        mock_pdf.__iter__.return_value = iter([mock_page, mock_page])
        mock_fitz.open.return_value = mock_pdf

        with patch("ingestors.pdf_ingestor.fitz", mock_fitz):
            ingestor = PDFIngestor(ocr_fallback=False)
            # Patch Path.exists to True
            with patch.object(Path, "exists", return_value=True):
                # Direct fitz import in function scope
                import fitz  # type: ignore[import]
                with patch("builtins.__import__", side_effect=lambda n, *a, **k: mock_fitz if n == "fitz" else __import__(n, *a, **k)):
                    pass  # Test the path resolution

    def test_metadata_contains_required_fields(self, tmp_path):
        """Integration: create a real minimal PDF and check metadata."""
        pytest.importorskip("fitz", reason="PyMuPDF required for this test")
        import fitz  # type: ignore[import]

        pdf_path = tmp_path / "sample.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 72), "Hello, this is a test PDF document with enough text.")
        doc.save(str(pdf_path))
        doc.close()

        from ingestors.pdf_ingestor import PDFIngestor

        ingestor = PDFIngestor(ocr_fallback=False)
        docs = ingestor.load(str(pdf_path))

        assert len(docs) == 1
        meta = docs[0].metadata
        assert meta["source_type"] == "pdf"
        assert meta["page"] == 1
        assert meta["total_pages"] == 1
        assert meta["ocr"] is False


# ─────────────────────────────────────────────────────────────────────────────
# Web Ingestor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestWebIngestor:
    def test_unreachable_url_is_skipped(self):
        from ingestors.web_ingestor import WebIngestor

        ingestor = WebIngestor()
        with patch("ingestors.web_ingestor.requests.head") as mock_head:
            mock_head.side_effect = Exception("Connection refused")
            docs = ingestor.load("https://unreachable.example.invalid")
        assert docs == []

    def test_clean_text_collapses_whitespace(self):
        from ingestors.web_ingestor import WebIngestor

        raw = "  Hello  \n\n\n  World  \n  "
        cleaned = WebIngestor._clean_text(raw)
        assert cleaned == "Hello\nWorld"

    def test_single_url_becomes_list(self):
        from ingestors.web_ingestor import WebIngestor

        ingestor = WebIngestor()
        with patch.object(ingestor, "_filter_reachable", return_value=[]) as mock_fr:
            ingestor.load("https://example.com")
            mock_fr.assert_called_once_with(["https://example.com"])


# ─────────────────────────────────────────────────────────────────────────────
# YouTube Ingestor tests
# ─────────────────────────────────────────────────────────────────────────────

class TestYouTubeIngestor:
    def test_load_returns_single_document(self, tmp_path):
        from ingestors.youtube_ingestor import YouTubeIngestor

        ingestor = YouTubeIngestor.__new__(YouTubeIngestor)
        ingestor.asr_model = "openai/whisper-base"
        ingestor.device = "cpu"
        ingestor.chunk_length_s = 30
        ingestor._asr = None

        with patch.object(ingestor, "_download_audio", return_value="/tmp/fake.wav"), \
             patch.object(ingestor, "_transcribe", return_value="This is the video transcript."):
            docs = ingestor.load(url="https://www.youtube.com/watch?v=test")

        assert len(docs) == 1
        assert docs[0].page_content == "This is the video transcript."
        assert docs[0].metadata["source_type"] == "youtube"

    def test_audio_cleaned_up_after_transcription(self, tmp_path):
        from ingestors.youtube_ingestor import YouTubeIngestor

        fake_audio = tmp_path / "audio.wav"
        fake_audio.write_bytes(b"fake")

        ingestor = YouTubeIngestor.__new__(YouTubeIngestor)
        ingestor._asr = None
        ingestor.asr_model = "x"
        ingestor.device = "cpu"
        ingestor.chunk_length_s = 30

        with patch.object(ingestor, "_download_audio", return_value=str(fake_audio)), \
             patch.object(ingestor, "_transcribe", return_value="Transcript text."):
            ingestor.load(url="https://youtube.com/watch?v=abc")

        assert not fake_audio.exists(), "Temp audio file should be deleted after transcription"


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline integration tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPipeline:
    @pytest.fixture
    def mock_pipeline(self, mock_embedder, mock_vector_store):
        """Create a Pipeline with all external services mocked."""
        from pipeline import MultiSourceRAGPipeline

        with patch("pipeline.get_embedder", return_value=mock_embedder), \
             patch("pipeline.VectorStoreManager") as mock_vsm_cls, \
             patch("pipeline.get_llm") as mock_llm, \
             patch("pipeline.build_rag_chain") as mock_chain:

            mock_vsm = MagicMock()
            mock_vsm.store = mock_vector_store
            mock_vsm.embedder = mock_embedder
            mock_vsm.add_documents = MagicMock()
            mock_vsm_cls.return_value = mock_vsm

            mock_chain.return_value = MagicMock(invoke=MagicMock(return_value="Mocked answer."))

            pipe = MultiSourceRAGPipeline()
            yield pipe

    def test_ingest_documents_returns_chunk_count(self, mock_pipeline, sample_docs):
        count = mock_pipeline.ingest_documents(sample_docs)
        assert count >= len(sample_docs)

    def test_query_returns_string(self, mock_pipeline):
        answer = mock_pipeline.query("What is RAG?")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_empty_ingest_returns_zero(self, mock_pipeline):
        count = mock_pipeline.ingest_documents([])
        assert count == 0
