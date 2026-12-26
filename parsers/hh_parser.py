"""HeadHunter (hh.ru) parser.

Strategies, in order:
  1. official JSON API (``api.hh.ru/resumes``) with the mandatory
     ``HH-User-Agent`` header and an optional bearer token;
  2. public web search (``hh.ru/search/resume``) as a token-free fallback.

City names are resolved to hh.ru ``area`` IDs dynamically through
``api.hh.ru/suggests/areas`` (with a fast local cache). Search keywords are
expanded with LLM-generated synonyms so even small cities return real resumes.
"""

import logging
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from config import HH_ACCESS_TOKEN, HH_USER_AGENT
from parsers import common

logger = logging.getLogger(__name__)

HH_API_URL = "https://api.hh.ru/resumes"
HH_SUGGESTS_AREAS_URL = "https://api.hh.ru/suggests/areas"
HH_WEB_SEARCH_URL = "https://hh.ru/search/resume"
HH_BASE = "https://hh.ru"

SOURCE = "HH.ru"

# Fast path for common cities; anything else is resolved dynamically.
HH_AREA_IDS: dict[str, int] = {
    "москва": 1,
    "moscow": 1,
    "санкт-петербург": 2,
    "спб": 2,
    "питер": 2,
    "saint petersburg": 2,
    "екатеринбург": 3,
    "новосибирск": 4,
    "иркутск": 35,
    "казань": 88,
    "нижний новгород": 66,
    "челябинск": 104,
    "самара": 78,
    "омск": 68,
    "ростов-на-дону": 76,
    "уфа": 99,
    "красноярск": 54,
    "воронеж": 26,
    "пермь": 72,
    "волгоград": 24,
    "краснодар": 53,
}

# Cache of city -> area id (including negative results) to avoid repeat calls.
_area_cache: dict[str, Optional[int]] = {}

# Cap the number of phrases we fan out per search to stay within time budgets.
MAX_PHRASES = 2


def _api_headers() -> dict[str, str]:
    """Headers required by the HH API (HH-User-Agent is mandatory)."""
    headers = {"HH-User-Agent": HH_USER_AGENT}
    if HH_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {HH_ACCESS_TOKEN}"
    return headers


async def _resolve_area(
    session: common.aiohttp.ClientSession, city: Optional[str]
) -> Optional[int]:
    """Resolve a Russian city name to an hh.ru area ID, dynamically if needed."""
    if not city:
        return None

    key = city.strip().lower()
    if key in _area_cache:
        return _area_cache[key]

    area = HH_AREA_IDS.get(key)
    if area is None:
        area = await _lookup_area(session, city)

    _area_cache[key] = area
    return area


async def _lookup_area(
    session: common.aiohttp.ClientSession, city: str
) -> Optional[int]:
    """Query the hh.ru suggests endpoint for a free-text city name."""
    try:
        data = await common.fetch_json(
            session,
            HH_SUGGESTS_AREAS_URL,
            params={"text": city},
            headers=_api_headers(),
        )
    except Exception as exc:  # noqa: BLE001 - resolution is best effort
        logger.info("Area lookup failed for %r: %s", city, exc)
        return None

    for item in data.get("items", []) if isinstance(data, dict) else []:
        raw_id = item.get("id")
        if raw_id is None:
            continue
        try:
            return int(raw_id)
        except (TypeError, ValueError):
            continue
    return None


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Search hh.ru resumes across all synonym phrases via API and/or web."""
    phrases = common.search_phrases(filters, limit=MAX_PHRASES) or [""]
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    session = common.new_session()
    try:
        area = await _resolve_area(session, filters.get("city"))
        for phrase in phrases:
            if len(results) >= limit:
                break
            remaining = limit - len(results)
            for batch in (
                await _search_api(session, filters, phrase, area, remaining),
                await _search_web(session, filters, phrase, area, remaining),
            ):
                for item in batch:
                    url = item.get("resume_url")
                    if url and url not in seen:
                        seen.add(url)
                        results.append(item)
    finally:
        await session.close()

    return results[:limit]


async def _search_api(
    session: common.aiohttp.ClientSession,
    filters: dict[str, Any],
    phrase: str,
    area: Optional[int],
    limit: int,
) -> list[dict[str, Any]]:
    """Query the official resumes API."""
    if limit <= 0:
        return []

    params: dict[str, Any] = {"per_page": min(limit, 25)}
    if phrase:
        params["text"] = phrase
    if area is not None:
        params["area"] = area

    try:
        data = await common.fetch_json(
            session, HH_API_URL, params=params, headers=_api_headers()
        )
    except common.RateLimitedError as exc:
        logger.info("hh.ru API rate limited: %s", exc)
        return []
    except Exception as exc:  # noqa: BLE001 - degrade to empty list
        logger.warning("hh.ru API request failed: %s", exc)
        return []

    items = data.get("items", []) if isinstance(data, dict) else []
    return [_map_api_resume(item) for item in items][:limit]


async def _search_web(
    session: common.aiohttp.ClientSession,
    filters: dict[str, Any],
    phrase: str,
    area: Optional[int],
    limit: int,
) -> list[dict[str, Any]]:
    """Scrape the public hh.ru resume search page."""
    if limit <= 0:
        return []

    params: dict[str, Any] = {}
    if phrase:
        params["text"] = phrase
    if area is not None:
        params["area"] = area

    try:
        html = await common.fetch_html(session, HH_WEB_SEARCH_URL, params=params)
    except common.RateLimitedError as exc:
        logger.info("hh.ru web search rate limited: %s", exc)
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("hh.ru web search failed: %s", exc)
        return []

    return _parse_web_html(html, filters, limit)


def _parse_web_html(
    html: str, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Extract resume cards from the hh.ru search page HTML."""
    soup = BeautifulSoup(html, "lxml")
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    city = filters.get("city")

    for anchor in soup.select('a[href*="/resume/"]'):
        href = anchor.get("href") or ""
        if "/resume/" not in href:
            continue
        url = urljoin(HH_BASE, href).split("?")[0]
        if not url or url in seen:
            continue

        label = common.clean_text(anchor.get_text(" "))
        if not label or len(label) < 3:
            continue

        seen.add(url)
        name, title = common.split_name_and_title(label)
        results.append(
            {
                "id": url.rsplit("/", 1)[-1] or common.make_id(url),
                "name": name or "Кандидат",
                "title": title or label,
                "city": city,
                "salary": None,
                "experience_years": None,
                "skills": [],
                "about": None,
                "resume_url": url,
                "source": SOURCE,
            }
        )
        if len(results) >= limit:
            break

    return results


def _map_api_resume(item: dict[str, Any]) -> dict[str, Any]:
    """Map an hh.ru API resume object into our internal candidate shape."""
    first = item.get("first_name")
    last = item.get("last_name")
    name = " ".join(p for p in (first, last) if p).strip() or "Без имени"

    area = item.get("area") or {}
    salary = item.get("salary") or {}
    skills = item.get("skills") or []
    resume_id = str(item.get("id", ""))

    return {
        "id": resume_id or common.make_id(item.get("alternate_url", "")),
        "name": name,
        "title": item.get("title") or "Без названия",
        "city": area.get("name"),
        "salary": salary.get("amount"),
        "experience_years": (item.get("total_experience") or {}).get("months"),
        "skills": [s.get("name") for s in skills if isinstance(s, dict)],
        "about": item.get("title"),
        "resume_url": item.get("alternate_url") or f"https://hh.ru/resume/{resume_id}",
        "source": SOURCE,
    }
