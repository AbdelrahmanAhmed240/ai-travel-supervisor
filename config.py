"""Application configuration and dynamic environment variable readers."""
from __future__ import annotations
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv()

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

def __getattr__(name: str) -> Any:
    """Support lazy/dynamic attribute lookups (`RAPIDAPI_KEY`, `NUITEE_API_KEY`)."""
    if name == "RAPIDAPI_KEY":
        return get_rapidapi_key()
    if name == "NUITEE_API_KEY":
        return get_nuitee_api_key()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")