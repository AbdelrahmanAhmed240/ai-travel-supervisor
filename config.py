"""Application configuration for Voyage AI.
Loads environment variables for Google Flights (RapidAPI), Hotels (Nuitée),
optional fallback endpoints, and Ollama.
"""
from __future__ import annotations
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_default_llm: Any = None

def get_rapidapi_key() -> str | None:
    """Read `RAPIDAPI_KEY` dynamically from the environment."""
    return (os.getenv("RAPIDAPI_KEY") or "").strip() or None

def get_nuitee_api_key() -> str | None:
    """Read `NUITEE_API_KEY` dynamically from the environment."""
    return (os.getenv("NUITEE_API_KEY") or "").strip() or None

def get_flight_fallback_url() -> str | None:
    """Read optional fallback flight API URL from the environment."""
    return (os.getenv("FLIGHT_FALLBACK_URL") or "").strip() or None

def get_hotel_fallback_url() -> str | None:
    """Read optional fallback hotel API URL from the environment."""
    return (os.getenv("HOTEL_FALLBACK_URL") or "").strip() or None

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

def get_model(**kwargs: Any) -> Any:
    """Alias for `get_llm()` used by the Travel Supervisor."""
    return get_llm(**kwargs)

def __getattr__(name: str) -> Any:
    """Support dynamic `RAPIDAPI_KEY`, `NUITEE_API_KEY`, and lazy `llm` lookups."""
    if name == "RAPIDAPI_KEY":
        return get_rapidapi_key()
    if name == "NUITEE_API_KEY":
        return get_nuitee_api_key()
    if name == "llm":
        return get_llm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")