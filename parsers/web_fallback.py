"""Web-search fallback.

When direct job-board requests are rate-limited (403/429) from cloud server IPs,
this module queries the public DuckDuckGo HTML endpoint with ``site:`` operators
to still surface real, direct resume links and snippets.
"""

import logging
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

from parsers import common

logger = logging.getLogger(__name__)

DDG_HTML_URL = "https://html.duckduckgo.com/html/"
MAX_QUERIES = 4


def _build_queries(filters: dict[str, Any]) -> list[str]:
    """Build site-restricted search queries for the major job boards."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or []))
    city = str(filters.get("city") or "")
    base = " ".join(p for p in (keywords, city) if p).strip()

    if base:
        return [
            f"site:hh.ru/resume {base}",
            f"site:avito.ru {base} резюме",
            f"site:rabota.ru резюме {base}",
            f"site:superjob.ru резюме {base}",
        ][:MAX_QUERIES]

    return ["site:hh.ru/resume вакансия резюме"][:MAX_QUERIES]


def _decode_ddg_url(href: str) -> Optional[str]:
    """Resolve DuckDuckGo redirect links into their real destination URL."""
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


def _is_relevant(url: str) -> bool:
    """Keep only links that point at an actual resume page."""
    lowered = url.lower()
    if "/resume/" in lowered and "hh.ru" in lowered:
        return True
    if "avito.ru" in lowered and "/rezume" in lowered:
        return True
    if "rabota.ru" in lowered and "resume" in lowered:
        return True
    if "superjob.ru" in lowered and "resume" in lowered:
        return True
    return False


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Search resumes indirectly through the DuckDuckGo HTML endpoint."""
    session = common.new_session()
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    city = filters.get("city")

    try:
        for query in _build_queries(filters):
            if len(results) >= limit:
                break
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
                logger.warning("DuckDuckGo request failed: %s", exc)
                continue

            _collect(html, city, results, seen, limit)
    finally:
        await session.close()

    return results[:limit]


def _collect(
    html: str,
    city: Optional[str],
    results: list[dict[str, Any]],
    seen: set[str],
    limit: int,
) -> None:
    """Parse one DuckDuckGo result page into candidate dicts."""
    soup = BeautifulSoup(html, "lxml")
    for node in soup.select(".result, .web-result"):
        anchor = node.select_one("a.result__a")
        if anchor is None:
            continue

        url = _decode_ddg_url(anchor.get("href") or "")
        if not url or url in seen or not _is_relevant(url):
            continue
        seen.add(url)

        label = common.clean_text(anchor.get_text(" "))
        snippet_node = node.select_one(".result__snippet")
        snippet = common.clean_text(snippet_node.get_text(" ")) if snippet_node else None
        name, title = common.split_name_and_title(label)

        results.append(
            {
                "id": common.make_id(url),
                "name": name or label or "Кандидат",
                "title": title or label or "Резюме",
                "city": city,
                "salary": None,
                "experience_years": None,
                "skills": [],
                "about": snippet,
                "resume_url": url,
                "source": common.source_badge(url),
            }
        )
        if len(results) >= limit:
            break
