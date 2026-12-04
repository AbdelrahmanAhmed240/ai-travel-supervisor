"""Strict URL parsing, validation, and booking link extraction helpers."""

from __future__ import annotations

import ipaddress
from typing import Any
from urllib.parse import urlparse

_BOOKING_URL_KEYS: tuple[str, ...] = (
    "buy_link",
    "booking_link",
    "booking_url",
    "url",
    "link",
)
_NESTED_URL_CONTAINERS: tuple[str, ...] = (
    "flight",
    "offer",
    "booking",
    "cheapest_flight",
)
_BLOCKED_LOCAL_HOSTS: tuple[str, ...] = (
    "localhost",
    ".localhost",
    ".local",
    ".internal",
)


def _is_blocked_hostname(hostname: str) -> bool:
    """Reject loopback, private, link-local, reserved IPs, and malformed hosts."""
    host = hostname.strip().lower().rstrip(".")
    if not host:
        return True

    if host == _BLOCKED_LOCAL_HOSTS[0] or host.endswith(_BLOCKED_LOCAL_HOSTS[1:]):
        return True

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Domain hostname: must contain a dot and no empty labels.
        if "." not in host:
            return True
        if host.startswith(".") or host.endswith(".") or ".." in host:
            return True
        return False

    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def is_valid_http_url(value: Any, *, require_https: bool = False) -> bool:
    """Validate that `value` is a safe HTTP(S) URL using urllib.parse.urlparse.

    Rejects empty values, non-HTTP(S) schemes, embedded credentials (`user:pass@`),
    whitespace/control characters, loopback/private/link-local IP addresses, and
    malformed hosts while allowing legitimate airline and booking domains.
    """
    if not isinstance(value, str):
        return False

    cleaned = value.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return False

    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return False

    allowed_schemes = ("https",) if require_https else ("http", "https")
    if parsed.scheme.lower() not in allowed_schemes:
        return False

    # Reject URLs embedding userinfo/credentials (phishing/SSRF vector).
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False

    hostname = parsed.hostname
    if not hostname or _is_blocked_hostname(hostname):
        return False

    return True


def _collect_url_candidates(entry: dict[str, Any]) -> list[Any]:
    """Collect URL candidate values from direct keys and 1-level nested dicts."""
    candidates: list[Any] = [entry.get(key) for key in _BOOKING_URL_KEYS]
    for container_key in _NESTED_URL_CONTAINERS:
        nested = entry.get(container_key)
        if isinstance(nested, dict):
            candidates.extend(nested.get(key) for key in _BOOKING_URL_KEYS)
    return candidates


def extract_booking_url(entry: Any, *, require_https: bool = False) -> str | None:
    """Extract an exact, validated booking URL from a flight or date record.

    Prefers HTTPS URLs over plain HTTP URLs when multiple fields exist.
    Never constructs, modifies, or guesses a URL.
    """
    if not isinstance(entry, dict):
        return None

    candidates = _collect_url_candidates(entry)

    # Pass 1: prefer HTTPS URLs.
    for value in candidates:
        if is_valid_http_url(value, require_https=True):
            return value.strip()

    if require_https:
        return None

    # Pass 2: allow plain HTTP only if no valid HTTPS URL exists.
    for value in candidates:
        if is_valid_http_url(value, require_https=False):
            return value.strip()

    return None
