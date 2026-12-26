"""Search-index parser covering every major Russian job board at once.

Boards such as Avito, Rabota.ru and SuperJob aggressively block cloud server
IPs, so instead of scraping them directly we query a search index with a small
number of focused queries (fewer Serper credits, one request per board group):
  1. Serper.dev (``SERPER_API_KEY``) when configured;
  2. the public DuckDuckGo HTML endpoint as a resilient fallback.

Google treats regional subdomains (``*.hh.ru``, ``*.superjob.ru``,
``*.zarplata.ru`` ...) as separate from the root domain, so a query pinned to
``site:hh.ru/resume`` silently excluded every city other than the ones Google
maps to the root. The queries therefore match the root domain and its regional
subdomains through ``inurl:`` path markers (``/resume/``, ``/rezume``) instead
of a fixed subdomain, and the URL validation accepts any regional subdomain.
This keeps searches working for Moscow, SPb, Irkutsk, Krasnoyarsk, Sochi,
Vladivostok and small towns alike. Only real, direct resume links are returned.
"""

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

# Universal queries: each matches the root board domain *and* all its regional
# subdomains (Google indexes ``*.hh.ru`` separately from ``hh.ru``). ``inurl:``
# pins the resume path so no fixed subdomain is required, keeping the search
# nationwide. The value is the ``num`` (max results) requested for that query.
SERPER_QUERIES: list[tuple[str, int]] = [
    ("site:hh.ru inurl:/resume/ {role} {city}", 15),
    ("site:avito.ru inurl:/rezume {role} {city}", 10),
    (
        "резюме {role} {city} "
        "(site:superjob.ru OR site:rabota.ru OR site:zarplata.ru)",
        10,
    ),
]


def _role_text(filters: dict[str, Any]) -> str:
    """Return the role keywords (falling back to the synonym list)."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or []))
    if not keywords:
        keywords = " ".join(str(k) for k in (filters.get("keywords_list") or []))
    return keywords.strip()


def _build_query(template: str, filters: dict[str, Any]) -> str:
    """Fill a query template with the role and city, collapsing blank slots."""
    query = template.format(
        role=_role_text(filters), city=str(filters.get("city") or "").strip()
    )
    return re.sub(r"\s+", " ", query).strip()


def _host_matches(host: str, root: str) -> bool:
    """True when ``host`` is ``root`` or one of its regional subdomains.

    ``irkutsk.hh.ru``, ``www.hh.ru`` and ``hh.ru`` all match ``hh.ru``;
    ``not-hh.ru`` does not.
    """
    return host == root or host.endswith("." + root)


def _is_relevant(url: str) -> bool:
    """Keep only resume links, accepting every regional subdomain.

    Regional boards live on subdomains (``irkutsk.hh.ru``, ``sochi.superjob.ru``,
    ``krasnoyarsk.zarplata.ru`` ...), so matching is done on the parsed hostname
    plus the resume path marker instead of a fragile full-string substring.
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if _host_matches(host, "hh.ru") and "/resume/" in path:
        return True
    if _host_matches(host, "avito.ru") and "/rezume" in path:
        return True
    if _host_matches(host, "superjob.ru"):
        return True
    if _host_matches(host, "rabota.ru"):
        return True
    if _host_matches(host, "zarplata.ru"):
        return True
    return False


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


async def _serper_search(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Query the Serper.dev Google index."""
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    session = common.new_session()
    try:
        for template, num in SERPER_QUERIES:
            if len(results) >= limit:
                break
            query = _build_query(template, filters)
            try:
                data = await common.fetch_json(
                    session,
                    SERPER_URL,
                    method="POST",
                    headers={
                        "X-API-KEY": SERPER_API_KEY,
                        "Content-Type": "application/json",
                    },
                    json_data={"q": query, "num": num, "gl": "ru", "hl": "ru"},
                )
            except Exception as exc:  # noqa: BLE001 - fallback covers failures
                logger.info("Serper query failed (%s): %s", query, exc)
                continue

            for item in (data or {}).get("organic", []):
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
    finally:
        await session.close()

    logger.info("Serper parser collected %s resumes.", len(results))
    return results


async def _public_search(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Fall back to the public DuckDuckGo HTML endpoint."""
    if limit <= 0:
        return []

    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    session = common.new_session()
    try:
        for template, _num in SERPER_QUERIES:
            if len(results) >= limit:
                break
            query = _build_query(template, filters)
            try:
                html = await common.fetch_html(
                    session,
                    DDG_HTML_URL,
                    params={"q": query},
                    headers={"Accept": "text/html,application/xhtml+xml"},
                )
            except common.RateLimitedError as exc:
                logger.info("DuckDuckGo rate limited: %s", exc)
                continue
            except Exception as exc:  # noqa: BLE001
                logger.info("DuckDuckGo query failed (%s): %s", query, exc)
                continue

            _collect_ddg(html, filters, results, seen, limit)
    finally:
        await session.close()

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
