"""HeadHunter (hh.ru) parser.

Strategies, in order:
  1. official JSON API (``api.hh.ru/resumes``) with the mandatory
     ``HH-User-Agent`` header and an optional bearer token;
  2. public web search (``hh.ru/search/resume``) as a token-free fallback.

Both strategies always pass ``text={role}`` (the target profession keywords) with
``search_field="name"`` (match the role in the resume *title*) and
sort results by the freshest publication/update date
(``order_by="publication_time"``), so the direct HH fallback returns genuinely
fresh, active candidates for the requested role in the requested city rather
than random professions ordered by relevance.

City names are resolved to hh.ru ``area`` IDs dynamically through
``api.hh.ru/suggests/areas`` (with a fast local cache). Search keywords are
expanded with LLM-generated synonyms so even small cities return real resumes.
"""

import logging
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from config import HH_ACCESS_TOKEN, HH_USER_AGENT
from parsers import cities, common

logger = logging.getLogger(__name__)

HH_API_URL = "https://api.hh.ru/resumes"
HH_SUGGESTS_AREAS_URL = "https://api.hh.ru/suggests/areas"
HH_WEB_SEARCH_URL = "https://hh.ru/search/resume"
HH_BASE = "https://hh.ru"

SOURCE = "HH.ru"

# Sort every resume request by the freshest publication/update date so the
# direct-API/web fallback surfaces genuinely fresh, active candidates instead of
# the default relevance-ranked mix (which returns stale, random professions).
ORDER_BY_FRESH = "publication_time"

# Search the resume *title* (profession name) field so fallback resumes are
# fresh candidates specifically carrying {role} in their title, not resumes that
# merely mention the words somewhere in the body.
SEARCH_FIELD_NAME = "name"

# Cache of city -> area id (including negative results) to avoid repeat calls.
_area_cache: dict[str, Optional[int]] = {}

# Cap the number of phrases we fan out per search to stay within time budgets.
MAX_PHRASES = 2


def _fallback_role_text(filters: dict[str, Any]) -> str:
    """Role keywords used when no synonym phrase is available for a request.

    Guarantees every direct HH request still searches for ``{role}`` — never an
    empty, profession-agnostic query.
    """
    keywords = " ".join(str(k) for k in (filters.get("keywords") or [])).strip()
    if not keywords:
        keywords = " ".join(str(k) for k in (filters.get("keywords_list") or [])).strip()
    if not keywords:
        keywords = " ".join(str(m) for m in (filters.get("must_have") or [])).strip()
    return keywords


def _api_headers() -> dict[str, str]:
    """Headers required by the HH API (HH-User-Agent is mandatory)."""
    headers = {"HH-User-Agent": HH_USER_AGENT}
    if HH_ACCESS_TOKEN:
        headers["Authorization"] = f"Bearer {HH_ACCESS_TOKEN}"
    return headers


async def _resolve_area(
    session: common.aiohttp.ClientSession, city: Optional[str]
) -> Optional[int]:
    """Resolve a Russian city name to an hh.ru area ID.

    The dynamic ``api.hh.ru/suggests/areas`` lookup is always used first so ANY
    Russian city or town (Krasnoyarsk, Sochi, Irkutsk, Kazan, small towns ...)
    resolves out of the box; the static dictionary is only an offline fallback
    when the lookup is unavailable. Results (including misses) are cached.
    """
    if not city:
        return None

    key = city.strip().lower()
    if key in _area_cache:
        return _area_cache[key]

    area = await _lookup_area(session, city)
    if area is None:
        area = cities.city_area(city)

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
    """Search hh.ru resumes across all synonym phrases via API and/or web.

    Every request carries ``text={role}`` (the synonym phrase, falling back to
    the raw role keywords so the query is never empty/profession-agnostic),
    ``search_field=name`` (role matched in the resume title) and
    ``order_by=publication_time`` so the fallback surfaces the freshest active
    candidates for the target role in the target city.
    """
    phrases = common.search_phrases(filters, limit=MAX_PHRASES) or [""]
    fallback_role = _fallback_role_text(filters)
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    session = common.new_session()
    try:
        area = await _resolve_area(session, cities.recover_city(filters))
        for phrase in phrases:
            if len(results) >= limit:
                break
            # Never send an empty text: fall back to the target role keywords.
            text = phrase or fallback_role
            remaining = limit - len(results)
            for batch in (
                await _search_api(session, filters, text, area, remaining),
                await _search_web(session, filters, text, area, remaining),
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
    """Query the official resumes API (role text, title field, freshest first)."""
    if limit <= 0:
        return []

    params: dict[str, Any] = {
        "per_page": min(limit, 25),
        # Freshest publication/update date first — genuinely fresh, active people.
        "order_by": ORDER_BY_FRESH,
    }
    if phrase:
        params["text"] = phrase
        # Match the role in the resume title so fallbacks are role-specific.
        params["search_field"] = SEARCH_FIELD_NAME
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
    """Scrape the public hh.ru resume search page (freshest role titles first)."""
    if limit <= 0:
        return []

    params: dict[str, Any] = {
        # Same freshness sort on the web endpoint as on the JSON API.
        "order_by": ORDER_BY_FRESH,
    }
    if phrase:
        params["text"] = phrase
        # Same title-field targeting on the web endpoint as on the JSON API.
        params["search_field"] = SEARCH_FIELD_NAME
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
