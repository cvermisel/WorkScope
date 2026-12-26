"""HeadHunter (hh.ru) parser.

Uses two strategies:
  1. the official JSON API (``api.hh.ru/resumes``) when ``HH_ACCESS_TOKEN`` is
     configured;
  2. public web search (``hh.ru/search/resume``) as a token-free fallback.

Both return uniformly shaped candidate dicts tagged with the ``HH.ru`` source.
Every failure degrades to an empty list so the aggregator can continue.
"""

import logging
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from config import HH_ACCESS_TOKEN
from parsers import common

logger = logging.getLogger(__name__)

HH_API_URL = "https://api.hh.ru/resumes"
HH_WEB_SEARCH_URL = "https://hh.ru/search/resume"
HH_BASE = "https://hh.ru"

SOURCE = "HH.ru"

# hh.ru area IDs for major Russian cities.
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


def _resolve_area(city: Optional[str]) -> Optional[int]:
    """Map a free-text city name to an hh.ru area ID."""
    if not city:
        return None
    return HH_AREA_IDS.get(city.strip().lower())


def _build_text(filters: dict[str, Any]) -> str:
    """Build the search text from keywords and must-have requirements."""
    parts = list(filters.get("keywords") or [])
    parts.extend(filters.get("must_have") or [])
    return " ".join(str(p) for p in parts).strip()


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Search hh.ru resumes through the API and/or public web search."""
    results: list[dict[str, Any]] = []
    session = common.new_session()
    try:
        results.extend(await _search_api(session, filters, limit))
        if len(results) < limit:
            results.extend(
                await _search_web(session, filters, limit - len(results))
            )
    finally:
        await session.close()
    return results[:limit]


async def _search_api(
    session: Any, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Query the official resumes API (requires an access token)."""
    if not HH_ACCESS_TOKEN:
        logger.info("HH_ACCESS_TOKEN missing; skipping hh.ru API.")
        return []

    params: dict[str, Any] = {"per_page": min(limit, 25)}
    text = _build_text(filters)
    if text:
        params["text"] = text
    area = _resolve_area(filters.get("city"))
    if area is not None:
        params["area"] = area

    headers = {"Authorization": f"Bearer {HH_ACCESS_TOKEN}"}
    try:
        async with session.get(HH_API_URL, params=params, headers=headers) as resp:
            if resp.status in (401, 403, 429):
                logger.info("hh.ru API rejected request (HTTP %s).", resp.status)
                return []
            if resp.status >= 400:
                logger.warning("hh.ru API error HTTP %s.", resp.status)
                return []
            data = await resp.json()
    except Exception as exc:  # noqa: BLE001 - degrade to empty list
        logger.warning("hh.ru API request failed: %s", exc)
        return []

    return [_map_api_resume(item) for item in data.get("items", [])][:limit]


async def _search_web(
    session: Any, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Scrape the public hh.ru resume search page."""
    params: dict[str, Any] = {}
    text = _build_text(filters)
    if text:
        params["text"] = text
    area = _resolve_area(filters.get("city"))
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
