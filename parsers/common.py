"""Shared helpers for the parsers package.

Centralizes HTTP fetching, text normalization, id generation and source/badge
mapping so every individual parser stays small and consistent.
"""

import hashlib
import logging
import re
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)

# Strict per-request timeout; the aggregator adds an even stricter per-source cap.
DEFAULT_TIMEOUT = 12

# Realistic desktop Chrome headers so job boards treat us as a normal browser.
DESKTOP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}


class RateLimitedError(RuntimeError):
    """Raised when a source answers 403/429, i.e. IP-based rate limiting."""


def new_session() -> aiohttp.ClientSession:
    """Create an aiohttp session pre-configured with browser headers."""
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT),
        headers=DESKTOP_HEADERS,
    )


async def fetch_html(
    session: aiohttp.ClientSession,
    url: str,
    *,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> str:
    """Fetch a page and return its HTML text.

    Raises RateLimitedError on 403/429 so callers can distinguish a temporary
    IP block from a genuine error, and RuntimeError on other 4xx/5xx responses.
    """
    merged = dict(DESKTOP_HEADERS)
    if headers:
        merged.update(headers)

    async with session.get(url, params=params, headers=merged) as resp:
        if resp.status in (403, 429):
            raise RateLimitedError(f"{url} -> HTTP {resp.status}")
        if resp.status >= 400:
            raise RuntimeError(f"{url} -> HTTP {resp.status}")
        return await resp.text()


def make_id(url: str) -> str:
    """Build a stable, collision-resistant id from a URL."""
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:16]


def clean_text(value: Any) -> Optional[str]:
    """Collapse whitespace and return None for empty values."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def to_int(value: Any) -> Optional[int]:
    """Extract an integer (e.g. a salary) from arbitrary text, else None."""
    if value is None:
        return None
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else None


def split_name_and_title(text: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Split a combined 'Иван Иванов, Python-разработчик' string."""
    cleaned = clean_text(text)
    if not cleaned:
        return None, None
    if "," in cleaned:
        name, title = cleaned.split(",", 1)
        return clean_text(name), clean_text(title)
    return cleaned, None


def source_badge(url: str) -> str:
    """Return the Russian source badge for a resume URL."""
    lowered = url.lower()
    if "hh.ru" in lowered:
        return "HH.ru"
    if "avito.ru" in lowered:
        return "Авито"
    if "rabota.ru" in lowered:
        return "Работа.ру"
    if "superjob.ru" in lowered:
        return "SuperJob"
    return "Веб"
