"""Avito Work (avito.ru) parser.

Scrapes the public resume listing (``avito.ru/{city_slug}/rezume``) and
extracts the candidate title, experience snippet, salary expectation and the
direct resume URL. Requests that hit an IP rate limit degrade to an empty list.
"""

import logging
from typing import Any, Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from parsers import common

logger = logging.getLogger(__name__)

AVITO_BASE = "https://www.avito.ru"
SOURCE = "Авито"

# City name -> Avito URL slug for major Russian cities.
AVITO_CITY_SLUGS: dict[str, str] = {
    "москва": "moskva",
    "moscow": "moskva",
    "санкт-петербург": "sankt-peterburg",
    "спб": "sankt-peterburg",
    "питер": "sankt-peterburg",
    "екатеринбург": "ekaterinburg",
    "новосибирск": "novosibirsk",
    "иркутск": "irkutsk",
    "казань": "kazan",
    "нижний новгород": "nizhniy_novgorod",
    "челябинск": "chelyabinsk",
    "самара": "samara",
    "омск": "omsk",
    "ростов-на-дону": "rostov-na-donu",
    "уфа": "ufa",
    "красноярск": "krasnoyarsk",
    "воронеж": "voronezh",
    "пермь": "perm",
    "волгоград": "volgograd",
    "краснодар": "krasnodar",
}
DEFAULT_CITY_SLUG = "moskva"


def _resolve_city_slug(city: Optional[str]) -> str:
    """Map a city name to an Avito slug, defaulting to Moscow."""
    if not city:
        return DEFAULT_CITY_SLUG
    return AVITO_CITY_SLUGS.get(city.strip().lower(), DEFAULT_CITY_SLUG)


def _build_query(filters: dict[str, Any]) -> str:
    """Build the free-text query from keywords and must-have requirements."""
    parts = list(filters.get("keywords") or [])
    parts.extend(filters.get("must_have") or [])
    return " ".join(str(p) for p in parts).strip()


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Search public resumes on Avito Work."""
    city = filters.get("city")
    slug = _resolve_city_slug(city)
    url = f"{AVITO_BASE}/{slug}/rezume"
    params: dict[str, Any] = {}
    query = _build_query(filters)
    if query:
        params["q"] = query

    session = common.new_session()
    try:
        html = await common.fetch_html(session, url, params=params)
    except common.RateLimitedError as exc:
        logger.info("Avito rate limited: %s", exc)
        return []
    except Exception as exc:  # noqa: BLE001 - degrade to empty list
        logger.warning("Avito request failed: %s", exc)
        return []
    finally:
        await session.close()

    return _parse_html(html, city, limit)


def _parse_html(
    html: str, city: Optional[str], limit: int
) -> list[dict[str, Any]]:
    """Extract candidate cards from an Avito resume listing page."""
    soup = BeautifulSoup(html, "lxml")
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    cards = soup.select('[data-marker="item"]') or soup.select(
        'div[class*="iva-item"]'
    )

    for card in cards:
        link = card.select_one(
            'a[data-marker="item-title"]'
        ) or card.select_one('a[href*="/rezume/"]')
        if link is None:
            continue
        href = link.get("href") or ""
        if "/rezume/" not in href:
            continue

        url = urljoin(AVITO_BASE, href).split("?")[0]
        if not url or url in seen:
            continue
        seen.add(url)

        title = common.clean_text(link.get_text(" ")) or "Кандидат"
        price = card.select_one('[data-marker="item-price"]')
        salary = common.to_int(price.get_text(" ")) if price else None

        snippet_node = card.select_one('[class*="iva-item-descriptionStep"]') or (
            card.select_one('[data-marker="item-specific-params"]')
        )
        snippet = common.clean_text(snippet_node.get_text(" ")) if snippet_node else None

        name, title_clean = common.split_name_and_title(title)
        results.append(
            {
                "id": common.make_id(url),
                "name": name or title,
                "title": title_clean or title,
                "city": city,
                "salary": salary,
                "experience_years": None,
                "skills": [],
                "about": snippet,
                "resume_url": url,
                "source": SOURCE,
            }
        )
        if len(results) >= limit:
            break

    return results
