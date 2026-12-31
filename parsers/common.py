"""Shared helpers for the parsers package.

Centralizes HTTP fetching (with retries + strict timeouts), text normalization,
id generation, source/badge mapping and search-phrase/keyword helpers so every
individual parser stays small and consistent.
"""

import asyncio
import hashlib
import json
import logging
import re
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)

# Strict per-request timeout (seconds) and automatic retry policy.
REQUEST_TIMEOUT = 10
MAX_ATTEMPTS = 2
BACKOFF_BASE = 0.6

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
    """Raised when a source prompts a hard block (403) or an exhausted 429."""


class RetryableError(RuntimeError):
    """Raised for transient failures (429/5xx) that may succeed on retry."""


def new_session() -> aiohttp.ClientSession:
    """Create an aiohttp session pre-configured with browser headers."""
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
        headers=DESKTOP_HEADERS,
    )


def _merge_headers(headers: Optional[dict[str, str]]) -> dict[str, str]:
    merged = dict(DESKTOP_HEADERS)
    if headers:
        merged.update(headers)
    return merged


async def _request(
    session: aiohttp.ClientSession,
    url: str,
    *,
    method: str = "GET",
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    json_data: Any = None,
) -> tuple[aiohttp.ClientResponse, str]:
    """Perform a request with retries and strict timeouts.

    Retries transient failures (429/5xx and network errors) up to MAX_ATTEMPTS
    with exponential backoff. Raises RateLimitedError on 403 / exhausted 429 and
    RuntimeError on other 4xx responses.
    """
    merged = _merge_headers(headers)
    last_exc: Optional[Exception] = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            async with session.request(
                method, url, params=params, headers=merged, json=json_data
            ) as resp:
                if resp.status == 403:
                    raise RateLimitedError(f"{url} -> HTTP 403")
                if resp.status == 429:
                    raise RetryableError(f"{url} -> HTTP 429")
                if resp.status >= 500:
                    raise RetryableError(f"{url} -> HTTP {resp.status}")
                if resp.status >= 400:
                    raise RuntimeError(f"{url} -> HTTP {resp.status}")
                # Fully read the body inside the retry loop.
                body = await resp.text()
                return resp, body
        except RateLimitedError:
            raise
        except (RetryableError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                await asyncio.sleep(BACKOFF_BASE * (2 ** (attempt - 1)))
                continue
            if isinstance(exc, RetryableError) and "429" in str(exc):
                raise RateLimitedError(str(exc)) from exc
            raise

    raise last_exc or RuntimeError("Request failed without an exception.")


async def fetch_html(
    session: aiohttp.ClientSession,
    url: str,
    *,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> str:
    """Fetch a page and return its HTML text (retrying transient failures)."""
    _resp, body = await _request(session, url, params=params, headers=headers)
    return body


async def fetch_json(
    session: aiohttp.ClientSession,
    url: str,
    *,
    method: str = "GET",
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    json_data: Any = None,
) -> Any:
    """Fetch a JSON document (retrying transient failures)."""
    _resp, body = await _request(
        session, url, method=method, params=params, headers=headers, json_data=json_data
    )
    try:
        return json.loads(body)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc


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
    if "t.me/" in lowered or "telegram" in lowered:
        return "Telegram"
    if "hh.ru" in lowered:
        return "HH.ru"
    if "avito.ru" in lowered:
        return "Авито"
    if "rabota.ru" in lowered:
        return "Работа.ру"
    if "superjob.ru" in lowered:
        return "SuperJob"
    if "zarplata.ru" in lowered:
        return "Зарплата.ру"
    return "Веб"


def search_phrases(filters: dict[str, Any], limit: int = 3) -> list[str]:
    """Return 1..limit deduplicated search phrases for a set of filters.

    Prefers LLM-generated synonyms (`keywords_list`), then falls back to the
    raw keywords, then to must-have requirements. Only for PVZ roles the phrase
    list is expanded with the PVZ/marketplace synonym group.
    """
    if is_pvz_filters(filters):
        return pvz_search_phrases(filters, limit=limit)
    phrases: list[str] = []
    for phrase in filters.get("keywords_list") or []:
        cleaned = clean_text(phrase)
        if cleaned:
            phrases.append(cleaned)

    if not phrases:
        joined = " ".join(str(k) for k in (filters.get("keywords") or [])).strip()
        if joined:
            phrases.append(joined)
        else:
            must = " ".join(str(m) for m in (filters.get("must_have") or [])).strip()
            if must:
                phrases.append(must)

    # Deduplicate while preserving order.
    unique: list[str] = []
    for phrase in phrases:
        if phrase not in unique:
            unique.append(phrase)
    return unique[:limit]


def keyword_tokens(filters: dict[str, Any]) -> list[str]:
    """Return lowercase keyword tokens (>= 3 chars) used to match free text."""
    tokens: set[str] = set()
    for phrase in filters.get("keywords_list") or []:
        tokens.update(str(phrase).lower().split())
    for keyword in filters.get("keywords") or []:
        tokens.update(str(keyword).lower().split())
    return [t for t in tokens if len(t) >= 3]


# --- Pickup-point (ПВЗ) roles: detection, query expansion & snippet matching ----
# Everything in this section applies ONLY when is_pvz_role / is_pvz_filters is True.
# Non-PVZ roles never enter these branches and keep their exact prior behavior.

PVZ_SYNONYMS: tuple[str, ...] = (
    "ПВЗ",
    "пункт выдачи",
    "Wildberries",
    "Ozon",
    "оператор выдачи",
    "менеджер по работе с клиентами",
)

# Boolean OR group used in Serper/Google queries and HH boolean text search.
PVZ_OR_GROUP = (
    '("ПВЗ" OR "пункт выдачи" OR "Wildberries" OR "Ozon" '
    'OR "оператор выдачи" OR "менеджер по работе с клиентами")'
)

# Job titles that commonly hide real PVZ experience (relaxed matching examples).
PVZ_RELAXED_TITLES: tuple[str, ...] = (
    "Продавец-кассир",
    "Администратор",
    "Менеджер по работе с клиентами",
)

# Case-insensitive role markers for pickup-point / marketplace delivery roles.
_PVZ_ROLE_RE = re.compile(
    r"(?:\bпвз|пункт\w*\s+выдач\w*|выдач\w*\s+заказ\w*|\bоператор\s+выдачи\b|"
    r"wildberries|\bwb\b|вайлдбер\w*|\bвб\b|\bozon\b|\bозон\b|"
    r"яндекс[\s.\-]*маркет|yandex[\s.\-]*market)",
    re.IGNORECASE,
)

# Markers proving a snippet/body (not only a title) belongs to a PVZ profile.
_PVZ_MENTION_RE = re.compile(
    r"(?:\bпвз|пункт\w*\s+выдач\w*|выдач\w*\s+заказ\w*|\bоператор\s+выдачи\b|"
    r"wildberries|\bwb\b|\bвб\b|вайлдбер\w*|\bozon\b|\bозон\b|"
    r"яндекс[\s.\-]*маркет|yandex[\s.\-]*market)",
    re.IGNORECASE,
)


def is_pvz_role(role: Any) -> bool:
    """Case-insensitive check for ПВЗ / WB / Wildberries / Ozon / Яндекс Маркет roles.

    Accepts a role string (or an iterable of keywords, or a filters dict).
    Non-PVZ roles such as "Автослесарь" or "Бариста" return False.
    """
    if role is None:
        return False
    if isinstance(role, dict):
        parts: list[Any] = [role.get("role"), role.get("title")]
        parts.extend(role.get("keywords") or [])
        parts.extend(role.get("keywords_list") or [])
        text = " ".join(str(p) for p in parts if p)
    elif isinstance(role, (list, tuple, set)):
        text = " ".join(str(p) for p in role if p)
    else:
        text = str(role)
    return bool(_PVZ_ROLE_RE.search(text))


def is_pvz_filters(filters: Optional[dict[str, Any]]) -> bool:
    """True when search filters target a PVZ role (checks role/keywords fields)."""
    if not isinstance(filters, dict):
        return False
    if filters.get("role") and is_pvz_role(filters["role"]):
        return True
    keywords = list(filters.get("keywords") or []) + list(
        filters.get("keywords_list") or []
    )
    return is_pvz_role(keywords)


def has_pvz_mention(text: Any) -> bool:
    """True when text (title, snippet or resume body) mentions a PVZ keyword."""
    if text is None:
        return False
    return bool(_PVZ_MENTION_RE.search(str(text)))


def is_pvz_profile_match(title: Any, body: Any) -> bool:
    """Relaxed PVZ matching: PVZ evidence accepted in title OR snippet/body.

    A resume titled "Продавец-кассир", "Администратор" or
    "Менеджер по работе с клиентами" therefore matches whenever its snippet/body
    mentions ПВЗ, пункт выдачи, Wildberries, Ozon, Яндекс Маркет, etc.
    """
    return has_pvz_mention(f"{title or ''} {body or ''}")


def pvz_query_role(role: Any = "") -> str:
    """Return the PVZ boolean OR-group (plus the user's exact role if distinct)."""
    clean_role = re.sub(r"\s+", " ", str(role or "").replace('"', "")).strip()
    inner = " OR ".join(f'"{s}"' for s in PVZ_SYNONYMS)
    synonyms_lower = {s.lower() for s in PVZ_SYNONYMS}
    if clean_role and clean_role.lower() not in synonyms_lower:
        return f'("{clean_role}" OR {inner})'
    return f"({inner})"


def pvz_search_phrases(filters: dict[str, Any], limit: int = 3) -> list[str]:
    """Phrases for direct HH search on PVZ roles: full PVZ OR-group + raw role."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or [])).strip()
    if not keywords:
        keywords = " ".join(
            str(k) for k in (filters.get("keywords_list") or [])
        ).strip()
    phrases: list[str] = [pvz_query_role(keywords)]
    synonyms_lower = {s.lower() for s in PVZ_SYNONYMS}
    if keywords and keywords.lower() not in synonyms_lower:
        phrases.append(keywords)

    unique: list[str] = []
    for phrase in phrases:
        if phrase and phrase not in unique:
            unique.append(phrase)
    return unique[: max(1, int(limit or 1))]
