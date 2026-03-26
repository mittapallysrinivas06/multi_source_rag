from __future__ import annotations

"""
core/llm.py — LLM factory and RAG chain builder.

Constructs a LangChain LCEL (LangChain Expression Language) chain:
    Retriever → Prompt → LLM → Output parser

Supports:
  • OpenAI GPT-4o / GPT-3.5-turbo   (cloud)
  • Ollama local models (llama3, mistral, …)  (local, no API key)

Usage:
    from core.llm import get_llm, build_rag_chain
    llm = get_llm()
    chain = build_rag_chain(retriever, llm)
    answer = chain.invoke({"question": "What is RAG?"})

Dependencies:
    pip install langchain-openai langchain-ollama
"""

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from config import settings
from utils.logger import get_logger

import os  # noqa: E402 — kept at bottom to avoid circular import issues

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default RAG system prompt
# ---------------------------------------------------------------------------

_RAG_SYSTEM_PROMPT = """You are a knowledgeable assistant.
Answer the question using ONLY the information provided in the context below.
If the context does not contain enough information to answer the question,
say "I don't have enough information to answer this question."

Context:
{context}
"""

_RAG_HUMAN_PROMPT = "Question: {question}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_llm(provider: str | None = None, **kwargs: Any) -> BaseChatModel:
    """
    Return a LangChain-compatible chat model.

    Parameters
    ----------
    provider : "openai" | "ollama" | None
        Defaults to ``settings.llm_provider``.
    **kwargs
        Forwarded to the underlying model constructor.
    """
    resolved = provider or settings.llm_provider

    if resolved == "openai":
        return _openai_llm(**kwargs)
    if resolved == "ollama":
        return _ollama_llm(**kwargs)

    raise ValueError(f"Unknown LLM provider '{resolved}'. Choose 'openai' or 'ollama'.")


def build_rag_chain(
    retriever: BaseRetriever,
    llm: BaseChatModel | None = None,
    system_prompt: str = _RAG_SYSTEM_PROMPT,
    human_prompt: str = _RAG_HUMAN_PROMPT,
) -> Any:
    """
    Assemble a LangChain LCEL RAG chain.

    Chain structure:
        { context: retriever | format_docs, question: passthrough }
          → prompt
          → llm
          → StrOutputParser

    Parameters
    ----------
    retriever : BaseRetriever
        The LangChain retriever produced by RAGRetriever.langchain_retriever.
    llm : BaseChatModel | None
        Chat model; defaults to ``get_llm()``.
    system_prompt : str
        System prompt template (must contain ``{context}`` placeholder).
    human_prompt : str
        Human prompt template (must contain ``{question}`` placeholder).

    Returns
    -------
    Runnable
        A LangChain runnable that accepts ``{"question": str}`` and returns
        a plain-text answer string.

    Example
    -------
    >>> chain = build_rag_chain(retriever)
    >>> answer = chain.invoke({"question": "Summarise the PDF"})
    """
    llm = llm or get_llm()

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", human_prompt),
        ]
    )

    def format_docs(docs: list) -> str:
        """Concatenate retrieved chunks into a single context string."""
        return "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')} | "
            f"Type: {d.metadata.get('source_type', 'unknown')}]\n{d.page_content}"
            for d in docs
        )

    rag_chain = (
        RunnableParallel(
            context=retriever | format_docs,
            question=RunnablePassthrough(),
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------


def _openai_llm(**kwargs: Any) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Install: pip install langchain-openai") from exc

    cfg = settings.openai
    log.info("Using OpenAI LLM '%s'", cfg.chat_model)
    # return ChatOpenAI(
    #     model=cfg.chat_model,
    #     api_key=cfg.api_key,
    #     temperature=cfg.temperature,
    #     max_tokens=cfg.max_tokens,
    #     **kwargs,
    # )

    return ChatOpenAI(
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base=os.getenv("OPENROUTER_BASE_URL"),
        model_name="gpt-4o-mini-2024-07-18",  # Or any model on OpenRouter
        default_headers={
            "HTTP-Referer": os.getenv("APP_URL"),
            "X-Title": os.getenv("APP_NAME"),
        },
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        **kwargs,
    )

def _ollama_llm(**kwargs: Any) -> BaseChatModel:
    """
    Local inference via Ollama.
    Start the server first: ``ollama serve`` and pull a model,
    e.g. ``ollama pull llama3``.
    """
    try:
        from langchain_ollama import ChatOllama  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Install: pip install langchain-ollama") from exc

    model = kwargs.pop("model", os.getenv("OLLAMA_MODEL", "llama3"))
    base_url = kwargs.pop("base_url", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    log.info("Using Ollama LLM '%s' at %s", model, base_url)
    return ChatOllama(model=model, base_url=base_url, **kwargs)


import os  # noqa: E402 — kept at bottom to avoid circular import issues
