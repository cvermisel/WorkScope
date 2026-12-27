"""Search-index parser covering the major Russian job boards at once.

Boards such as Avito, Rabota.ru, SuperJob and Zarplata.ru aggressively block
cloud server IPs, so instead of scraping them directly we query a search index:
  1. Serper.dev (``SERPER_API_KEY``) when configured — three plain Google queries
     run concurrently so all complete in ~1.5s;
  2. the public DuckDuckGo HTML endpoint as a resilient fallback.

The three Serper queries cover all five supported boards and use the city's
regional address (``irkutsk.hh.ru``, ``avito.ru/irkutsk``) so results are not
limited to Moscow. The request is kept in the clean, standard API format
(``X-API-KEY`` + ``Content-Type`` headers, a JSON body with only
``q``/``gl``/``hl``/``num``); any non-200 response body is logged verbatim so
the exact reason for a 400/403 is immediately visible in the production logs.
Only candidate profiles are kept — obvious employer vacancy pages are filtered
out.
"""

import asyncio
import json
import logging
import re
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

from config import SERPER_API_KEY
from parsers import common

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"
DDG_HTML_URL = "https://html.duckduckgo.com/html/"

# Every Serper query asks for up to 15 results.
SERPER_NUM = 15

# Root domains of the five supported job boards (regional subdomains included).
_BOARD_ROOTS = ("hh.ru", "avito.ru", "superjob.ru", "rabota.ru", "zarplata.ru")
# Obvious employer vacancy paths — always dropped so only candidates are shown.
_VACANCY_PATH_MARKERS = ("/vacancy/", "/vakansii/")

# Cyrillic city name -> Latin subdomain slug for the major cities the bot covers.
_CITY_SLUGS = {
    "москва": "moskva",
    "санкт-петербург": "sankt-peterburg",
    "спб": "sankt-peterburg",
    "питер": "sankt-peterburg",
    "новосибирск": "novosibirsk",
    "екатеринбург": "ekaterinburg",
    "казань": "kazan",
    "нижний новгород": "nizhniy-novgorod",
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
    "иркутск": "irkutsk",
    "владивосток": "vladivostok",
    "сочи": "sochi",
    "калининград": "kaliningrad",
    "хабаровск": "khabarovsk",
    "томск": "tomsk",
    "тюмень": "tyumen",
}

# Standard Cyrillic -> Latin transliteration, used for any city not in the map.
_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _role_text(filters: dict[str, Any]) -> str:
    """Return the role keywords (falling back to the synonym list)."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or []))
    if not keywords:
        keywords = " ".join(str(k) for k in (filters.get("keywords_list") or []))
    return keywords.strip()


def _city_slug(city: str) -> str:
    """Return the Latin subdomain slug for a Russian city name.

    Curated major cities use an exact slug; every other city falls back to a
    standard Cyrillic-to-Latin transliteration so regional subdomains still work.
    """
    key = re.sub(r"\s+", " ", str(city or "").strip().lower()).replace("ё", "е")
    if key in _CITY_SLUGS:
        return _CITY_SLUGS[key]
    slug = "".join(_TRANSLIT.get(ch, ch) for ch in key)
    slug = re.sub(r"[^a-z0-9]+", "-", slug)
    return slug.strip("-")


def _hh_domain(city: str, slug: str) -> str:
    """Return the HH subdomain for a city (``hh.ru`` for Moscow / unknown)."""
    if not slug or slug == "moskva":
        return "hh.ru"
    return f"{slug}.hh.ru"


def build_queries(filters: dict[str, Any]) -> list[tuple[str, int]]:
    """Build the three concurrent Serper queries covering all five boards.

    Query 1 targets HH (regional subdomain), query 2 targets Avito's city
    section and query 3 targets SuperJob + Rabota.ru + Zarplata.ru together.
    Each entry is ``(query, num)``.
    """
    role = _role_text(filters)
    city = str(filters.get("city") or "").strip()
    slug = _city_slug(city)
    hh = _hh_domain(city, slug)
    avito = f"site:avito.ru/{slug} {role} резюме" if slug else f"site:avito.ru {role} резюме"
    raw = [
        f"site:{hh}/resume {role}",
        avito,
        f"(site:superjob.ru OR site:rabota.ru OR site:zarplata.ru) {role} {city} резюме",
    ]
    return [(re.sub(r"\s+", " ", q).strip(), SERPER_NUM) for q in raw]


def _host_matches(host: str, root: str) -> bool:
    """True when ``host`` is ``root`` or one of its regional subdomains.

    ``irkutsk.hh.ru``, ``www.hh.ru`` and ``hh.ru`` all match ``hh.ru``;
    ``not-hh.ru`` does not.
    """
    return host == root or host.endswith("." + root)


def _is_relevant(url: str) -> bool:
    """Accept candidate profiles from the five boards, never employer vacancies.

    A URL qualifies when its host is one of the supported boards (or a regional
    subdomain such as ``irkutsk.hh.ru``) and its path is not an obvious vacancy
    page (``/vacancy/`` or ``/vakansii/``).
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if not any(_host_matches(host, root) for root in _BOARD_ROOTS):
        return False
    return not any(marker in path for marker in _VACANCY_PATH_MARKERS)


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Query HH / Avito / Rabota / SuperJob / Zarplata resumes via search index."""
    results: list[dict[str, Any]] = []

    if SERPER_API_KEY:
        results.extend(await _serper_search(filters, limit))

    if len(results) < limit:
        results.extend(await _public_search(filters, limit - len(results)))

    return results[:limit]


async def _serper_query(
    session: common.aiohttp.ClientSession, query: str, num: int
) -> dict[str, Any]:
    """POST a single query to Serper and return its JSON payload.

    The request uses the clean, standard Serper format: an ``X-API-KEY`` header
    plus a strict JSON body containing only ``q``/``gl``/``hl``/``num`` (no extra
    fields and no ``None`` values). Whenever the response is not HTTP 200 the
    full body is logged verbatim, so the exact reason for a 400/403 is visible in
    the Render logs instead of just the status code.
    """
    headers = {
        "X-API-KEY": SERPER_API_KEY.strip(),
        "Content-Type": "application/json",
    }
    payload = {"q": query, "gl": "ru", "hl": "ru", "num": num}
    async with session.post(SERPER_URL, headers=headers, json=payload) as resp:
        body = await resp.text()
        if resp.status != 200:
            logger.error(
                "Serper query failed -> HTTP %s | query=%r | body=%s",
                resp.status,
                query,
                body[:500],
            )
            raise RuntimeError(f"Serper HTTP {resp.status}")
    try:
        return json.loads(body)
    except (ValueError, TypeError) as exc:
        logger.error("Serper returned invalid JSON: %s | body=%s", exc, body[:300])
        raise RuntimeError(f"Serper invalid JSON: {exc}") from exc


async def _serper_search(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Query the Serper.dev Google index with all three queries concurrently.

    Running the three plain queries through ``asyncio.gather`` keeps the whole
    source at roughly one request's latency (~1.5s) instead of the sequential
    sum that previously tripped the per-source timeout.
    """
    queries = build_queries(filters)

    session = common.new_session()
    try:
        payloads = await asyncio.gather(
            *(_serper_query(session, query, num) for query, num in queries),
            return_exceptions=True,
        )
    finally:
        await session.close()

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for (query, _num), payload in zip(queries, payloads):
        if isinstance(payload, BaseException):
            # e.g. HTTP 400 from a malformed query — logged, never fatal.
            logger.info("Serper query failed (%s): %s", query, payload)
            continue
        for item in (payload or {}).get("organic", []):
            url = item.get("link")
            if not url or url in seen or not _is_relevant(url):
                continue
            seen.add(url)
            results.append(
                _build_candidate(
                    url=url,
                    title=item.get("title"),
                    snippet=item.get("snippet"),
                    filters=filters,
                )
            )
            if len(results) >= limit:
                break
        if len(results) >= limit:
            break

    logger.info("Serper parser collected %s resumes.", len(results))
    return results


async def _public_search(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Fall back to the public DuckDuckGo HTML endpoint (queries concurrent)."""
    if limit <= 0:
        return []

    queries = [query for query, _num in build_queries(filters)]

    session = common.new_session()
    try:
        pages = await asyncio.gather(
            *(
                common.fetch_html(
                    session,
                    DDG_HTML_URL,
                    params={"q": query},
                    headers={"Accept": "text/html,application/xhtml+xml"},
                )
                for query in queries
            ),
            return_exceptions=True,
        )
    finally:
        await session.close()

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for query, page in zip(queries, pages):
        if len(results) >= limit:
            break
        if isinstance(page, BaseException):
            logger.info("DuckDuckGo query failed (%s): %s", query, page)
            continue
        _collect_ddg(page, filters, results, seen, limit)

    logger.info("Public search fallback collected %s resumes.", len(results))
    return results


def _collect_ddg(
    html: str,
    filters: dict[str, Any],
    results: list[dict[str, Any]],
    seen: set[str],
    limit: int,
) -> None:
    soup = BeautifulSoup(html, "lxml")
    for node in soup.select(".result, .web-result"):
        anchor = node.select_one("a.result__a")
        if anchor is None:
            continue

        url = _decode_ddg_url(anchor.get("href") or "")
        if not url or url in seen or not _is_relevant(url):
            continue
        seen.add(url)

        snippet_node = node.select_one(".result__snippet")
        snippet = common.clean_text(snippet_node.get_text(" ")) if snippet_node else None
        results.append(
            _build_candidate(
                url=url,
                title=common.clean_text(anchor.get_text(" ")),
                snippet=snippet,
                filters=filters,
            )
        )
        if len(results) >= limit:
            break


def _decode_ddg_url(href: str) -> Optional[str]:
    if not href:
        return None
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0])
    return href


def _build_candidate(
    url: str,
    title: Optional[str],
    snippet: Optional[str],
    filters: dict[str, Any],
) -> dict[str, Any]:
    name, role = common.split_name_and_title(title)
    return {
        "id": common.make_id(url),
        "name": name or "Кандидат",
        "title": role or common.clean_text(title) or "Резюме",
        "city": filters.get("city"),
        "salary": None,
        "experience_years": None,
        "skills": [],
        "about": snippet,
        "resume_url": url,
        "source": common.source_badge(url),
    }
