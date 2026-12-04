"""Application configuration for Voyage AI.

Loads environment variables for RapidAPI and Ollama and exposes dynamic
configuration helpers plus a lazy `get_llm()` factory so modules that only
need environment settings do not eagerly import or initialize LangChain/Ollama.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_default_llm: Any = None


def get_rapidapi_key() -> str | None:
    """Read `RAPIDAPI_KEY` dynamically from the current process environment."""
    return (os.getenv("RAPIDAPI_KEY") or "").strip() or None


def get_llm(
    *,
    model: str | None = None,
    base_url: str | None = None,
    temperature: float = 0,
) -> Any:
    """Lazily construct and return a `ChatOllama` instance."""
    global _default_llm

    from langchain_ollama import ChatOllama

    is_default_call = model is None and base_url is None and temperature == 0
    if is_default_call and _default_llm is not None:
        return _default_llm

    instance = ChatOllama(
        model=model or OLLAMA_MODEL,
        base_url=base_url or OLLAMA_BASE_URL,
        temperature=temperature,
    )

    if is_default_call:
        _default_llm = instance

    return instance


def __getattr__(name: str) -> Any:
    """Support dynamic `RAPIDAPI_KEY` and lazy `llm` lookups on `config`."""
    if name == "RAPIDAPI_KEY":
        return get_rapidapi_key()
    if name == "llm":
        return get_llm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
