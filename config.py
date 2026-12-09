"""Application configuration and dynamic environment variable readers."""
from __future__ import annotations
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")

_default_llm: Any = None

def _env(name: str) -> str | None:
    """Read and strip an environment variable dynamically."""
    return (os.getenv(name) or "").strip() or None

def get_rapidapi_key() -> str | None:
    return _env("RAPIDAPI_KEY")

def get_nuitee_api_key() -> str | None:
    return _env("NUITEE_API_KEY")

def get_flight_fallback_url() -> str | None:
    return _env("FLIGHT_FALLBACK_URL")

def get_hotel_fallback_url() -> str | None:
    return _env("HOTEL_FALLBACK_URL")

def get_serpapi_key(fallback_env: str | None = None) -> str | None:
    """Return a SerpApi API key from `fallback_env` or configured fallback URL variables."""
    env_names = (fallback_env,) if fallback_env else ("FLIGHT_FALLBACK_URL", "HOTEL_FALLBACK_URL")
    for env_name in env_names:
        candidate = _env(env_name)
        if candidate and not candidate.lower().startswith(("http://", "https://")):
            return candidate
    return None

def get_llm(
    *,
    model: str | None = None,
    base_url: str | None = None,
    temperature: float = 0,
) -> Any:
    """Lazily construct and return a `ChatOllama` instance."""
    global _default_llm

    from langchain_ollama import ChatOllama

    is_default = model is None and base_url is None and temperature == 0
    if is_default and _default_llm is not None:
        return _default_llm

    instance = ChatOllama(
        model=model or OLLAMA_MODEL,
        base_url=base_url or OLLAMA_BASE_URL,
        temperature=temperature,
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    if is_default:
        _default_llm = instance
    return instance


def get_model(**kwargs: Any) -> Any:
    """Alias for `get_llm()` used by the Travel Supervisor."""
    return get_llm(**kwargs)


def __getattr__(name: str) -> Any:
    """Support lazy/dynamic attribute lookups (`RAPIDAPI_KEY`, `NUITEE_API_KEY`, `llm`)."""
    if name == "RAPIDAPI_KEY":
        return get_rapidapi_key()
    if name == "NUITEE_API_KEY":
        return get_nuitee_api_key()
    if name == "llm":
        return get_llm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")