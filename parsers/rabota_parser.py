"""Rabota.ru and SuperJob.ru parser.

Combines public resume search on both boards. Each board has its own search
endpoint and DOM conventions, so they are parsed separately but exposed through
a single ``search_resumes`` entry point used by the aggregator.
"""

import logging
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from parsers import common

logger = logging.getLogger(__name__)

RABOTA_SEARCH_URL = "https://www.rabota.ru/search/resume"
SUPERJOB_SEARCH_URL = "https://www.superjob.ru/resume/search_resume.html"

RABOTA_SOURCE = "Работа.ру"
SUPERJOB_SOURCE = "SuperJob"


def _build_query(filters: dict[str, Any]) -> str:
    """Build the free-text query including the target city when present."""
    parts = list(filters.get("keywords") or [])
    parts.extend(filters.get("must_have") or [])
    if filters.get("city"):
        parts.append(str(filters["city"]))
    return " ".join(str(p) for p in parts).strip()


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Search resumes on both rabota.ru and superjob.ru."""
    session = common.new_session()
    try:
        results = await _search_rabota(session, filters, limit)
        if len(results) < limit:
            results.extend(
                await _search_superjob(session, filters, limit - len(results))
            )
    finally:
        await session.close()
    return results[:limit]


async def _search_rabota(
    session: Any, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {}
    query = _build_query(filters)
    if query:
        params["query"] = query

    try:
        html = await common.fetch_html(session, RABOTA_SEARCH_URL, params=params)
    except common.RateLimitedError as exc:
        logger.info("rabota.ru rate limited: %s", exc)
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("rabota.ru request failed: %s", exc)
        return []

    return _parse_generic(html, RABOTA_SOURCE, filters, limit, "www.rabota.ru")


async def _search_superjob(
    session: Any, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {}
    query = _build_query(filters)
    if query:
        params["keywords"] = query

    try:
        html = await common.fetch_html(session, SUPERJOB_SEARCH_URL, params=params)
    except common.RateLimitedError as exc:
        logger.info("superjob.ru rate limited: %s", exc)
        return []
    except Exception as exc:  # noqa: BLE001
        logger.warning("superjob.ru request failed: %s", exc)
        return []

    return _parse_generic(html, SUPERJOB_SOURCE, filters, limit, "www.superjob.ru")


def _parse_generic(
    html: str,
    source: str,
    filters: dict[str, Any],
    limit: int,
    base_host: str,
) -> list[dict[str, Any]]:
    """Parse resume links shared by rabota.ru and superjob.ru layouts."""
    soup = BeautifulSoup(html, "lxml")
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    city = filters.get("city")

    for anchor in soup.select('a[href*="/resume"]'):
        href = anchor.get("href") or ""
        if "/resume" not in href:
            continue

        url = urljoin(f"https://{base_host}", href).split("?")[0]
        if not url or url in seen:
            continue

        label = common.clean_text(anchor.get_text(" "))
        if not label or len(label) < 3:
            continue

        seen.add(url)
        name, title = common.split_name_and_title(label)
        results.append(
            {
                "id": common.make_id(url),
                "name": name or "Кандидат",
                "title": title or label,
                "city": city,
                "salary": None,
                "experience_years": None,
                "skills": [],
                "about": None,
                "resume_url": url,
                "source": source,
            }
        )
        if len(results) >= limit:
            break

    return results
