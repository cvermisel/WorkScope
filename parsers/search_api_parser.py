"""Search-index parser covering the major Russian job boards at once.

Boards such as Avito, Rabota.ru, SuperJob and Zarplata.ru aggressively block
cloud server IPs, so instead of scraping them directly we query a search index:
  1. Serper.dev (``SERPER_API_KEY``) when configured — three plain Google queries
     run concurrently so all complete in ~1.5s;
  2. the public DuckDuckGo HTML endpoint, used only when Serper is unavailable or
     returned nothing.

No individual profile page is fetched here: the aggregator enriches the top
profiles concurrently, so this parser returns its deduplicated results as soon
as the concurrent search requests finish.

The three Serper queries use plain natural-language keywords — no ``site:`` or
``/`` operators, no quoted ``-"..."`` negative operators and no ``tbs`` field, all
of which free Serper accounts reject ("Query pattern not allowed for free
accounts"). The request is kept in the minimal, standard API format (``X-API-KEY``
plus ``Content-Type`` headers, a JSON body with ``q``/``gl``/``hl``/``num``) that
already returned ``HTTP 200``; ``num`` is 25 so the wider net surfaces Avito/
SuperJob resume pages buried under category paths. Recency and inactivity are
therefore enforced in Python, not at query time: ``_is_relevant`` keeps real
candidate resumes — hh.ru by path, and Avito/SuperJob/Rabota/Zarplata by their
Google title/snippet (a resume mentions "резюме"/"ищу работу"/"опыт" and is not an
employer ad) — while the aggregator and ``llm_service`` drop closed
("не ищет работу") resumes, stale zombies older than ``current_year - 1`` and
unverified category stubs. Anything non-200 is logged verbatim so the exact
reason for a 400/403 is immediately visible in the production logs.
"""

import asyncio
import json
import logging
import re
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

import diagnostics
from config import SERPER_API_KEY
from parsers import common

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"
DDG_HTML_URL = "https://html.duckduckgo.com/html/"

# Every Serper query asks for up to 25 results — a wider net so Avito/SuperJob
# resume pages (buried under category/unstructured paths) still surface.
SERPER_NUM = 25

# Root domains of the five supported job boards (regional subdomains included).
_BOARD_ROOTS = ("hh.ru", "avito.ru", "superjob.ru", "rabota.ru", "zarplata.ru")
# Boards (other than HH) that block direct HTML scraping from cloud IPs and bury
# their resumes under unstructured/category paths (e.g. Avito
# /predlozheniya_uslug/), so they are judged by the search title/snippet instead
# of the URL path.
_NON_HH_ROOTS = ("avito.ru", "superjob.ru", "rabota.ru", "zarplata.ru")
# Positive markers: a non-HH result must clearly be a candidate resume — the
# Google title or snippet mentions one of these.
_RESUME_HINT_MARKERS = ("резюме", "ищу работу", "опыт")
# Negative markers: an employer job ad is never a candidate.
_VACANCY_HINT_MARKERS = ("требуется", "вакансия компании")
# hh.ru category/directory pages — always dropped (hh.ru resume URLs are
# well-structured, so its path alone is a reliable filter).
_HH_EXCLUDED_PATH_MARKERS = (
    "/resumes/",  # chelyabinsk.hh.ru/resumes/buhgalter-...
    "/resume/category-",  # hh.ru category listing
)
# Employer/vacancy paths — dropped on every board.
_VACANCY_PATH_MARKERS = ("/vakansii/", "/vacancy/")


def _role_text(filters: dict[str, Any]) -> str:
    """Return the role keywords (falling back to the synonym list)."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or []))
    if not keywords:
        keywords = " ".join(str(k) for k in (filters.get("keywords_list") or []))
    return keywords.strip()


def build_queries(filters: dict[str, Any]) -> list[tuple[str, int]]:
    """Build the concurrent plain-language Serper queries targeting live resumes.

    Free Serper accounts reject any query that contains ``site:``, ``/`` or quoted
    ``-"..."`` negative operators ("Query pattern not allowed for free accounts"),
    so each query is pure natural language using the board's brand name —
    recency/inactivity are enforced in Python afterwards, never at query time:

      * Query 1 (HH): ``{role} {city} резюме hh``
      * Query 2 (Avito): ``{role} {city} резюме авито``
      * Query 3 (SuperJob + Rabota + Zarplata):
        ``{role} {city} резюме superjob работа зарплата``

    Category/directory URLs are dropped in Python by ``_is_relevant``. Each entry
    is ``(query, num)``.
    """
    role = _role_text(filters)
    city = str(filters.get("city") or "").strip()
    raw = [
        f"{role} {city} резюме hh",
        f"{role} {city} резюме авито",
        f"{role} {city} резюме superjob работа зарплата",
    ]
    return [(re.sub(r"\s+", " ", q).strip(), SERPER_NUM) for q in raw]


def _host_matches(host: str, root: str) -> bool:
    """True when ``host`` is ``root`` or one of its regional subdomains.

    ``irkutsk.hh.ru``, ``www.hh.ru`` and ``hh.ru`` all match ``hh.ru``;
    ``not-hh.ru`` does not.
    """
    return host == root or host.endswith("." + root)


def _is_relevant(
    url: str, title: Optional[str] = None, snippet: Optional[str] = None
) -> bool:
    """Accept real candidate resumes, never category/directory or vacancy pages.

    A URL qualifies when its host is one of the supported boards (or a regional
    subdomain such as ``irkutsk.hh.ru``) and it is not an employer vacancy path
    (``/vakansii/``, ``/vacancy/``). hh.ru resume URLs are well-structured, so its
    remaining category directories (``/resumes/``, ``/resume/category-``) are
    dropped by path alone.

    Avito/SuperJob/Rabota/Zarplata block HTML scraping and bury their resumes
    under unstructured/category paths (e.g. Avito ``/predlozheniya_uslug/``), so a
    path lacking ``/resume/`` is NOT a reason to reject them: they are accepted on
    the strength of the Google ``title``/``snippet`` instead — a genuine candidate
    mentions "резюме", "ищу работу" or "опыт" and is not an employer job ad
    ("требуется", "вакансия компании").
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if not any(_host_matches(host, root) for root in _BOARD_ROOTS):
        return False
    if any(marker in path for marker in _VACANCY_PATH_MARKERS):
        return False
    if _host_matches(host, "hh.ru"):
        return not any(marker in path for marker in _HH_EXCLUDED_PATH_MARKERS)
    text = f"{title or ''} {snippet or ''}".lower()
    if any(marker in text for marker in _VACANCY_HINT_MARKERS):
        return False
    return any(marker in text for marker in _RESUME_HINT_MARKERS)


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Query HH / Avito / Rabota / SuperJob / Zarplata resumes via search index.

    With Serper configured the deduplicated organic results are returned as soon
    as the three concurrent API calls finish (~1.5s total). The aggregator already
    enriches the top profiles concurrently, so fetching individual pages here
    would only duplicate that work and push this source past its per-source
    timeout. The DuckDuckGo HTML fallback runs only when Serper is unavailable or
    returned nothing; both cases are recorded in the diagnostics trace.
    """
    trace = diagnostics.get_trace()
    if SERPER_API_KEY:
        serper_results = await _serper_search(filters, limit)
        if serper_results:
            return serper_results[:limit]
        if trace is not None:
            trace.warn("serper", "Serper вернул 0 резюме, включаю DuckDuckGo fallback")
    elif trace is not None:
        trace.warn("serper", "SERPER_API_KEY не задан, использую DuckDuckGo fallback")

    return (await _public_search(filters, limit))[:limit]


async def _serper_query(
    session: common.aiohttp.ClientSession, query: str, num: int
) -> dict[str, Any]:
    """POST a single query to Serper and return its JSON payload.

    The request uses the minimal, standard Serper format that free accounts
    accept: an ``X-API-KEY`` header plus a strict JSON body containing only
    ``q``/``gl``/``hl``/``num`` (no ``tbs`` field, no quoted ``-"..."`` operator —
    both are rejected with "Query pattern not allowed for free accounts"). Whenever
    the response is not HTTP 200 the full body is logged verbatim, so the exact
    reason for a 400/403 is visible in the Render logs instead of just the status
    code.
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
            trace = diagnostics.get_trace()
            if trace is not None:
                trace.error(
                    "serper",
                    f"query={query!r} -> HTTP {resp.status}: {body[:200]}",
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
    trace = diagnostics.get_trace()
    for (query, _num), payload in zip(queries, payloads):
        if isinstance(payload, BaseException):
            # e.g. HTTP 400 from a malformed query — logged, never fatal, but the
            # black-box report still shows this query so a partial Serper failure
            # is never hidden by the queries that succeeded.
            logger.info("Serper query failed (%s): %s", query, payload)
            if trace is not None:
                trace.serper.append(
                    {"query": query, "http": "ошибка", "organic": 0, "kept": 0}
                )
            continue
        organic = (payload or {}).get("organic", []) or []
        kept_before = len(results)
        for item in organic:
            url = item.get("link")
            title = item.get("title")
            snippet = item.get("snippet")
            if not url or url in seen or not _is_relevant(url, title, snippet):
                continue
            seen.add(url)
            results.append(
                _build_candidate(
                    url=url,
                    title=title,
                    snippet=snippet,
                    filters=filters,
                )
            )
            if len(results) >= limit:
                break
        if trace is not None:
            trace.serper.append(
                {
                    "query": query,
                    "http": 200,
                    "organic": len(organic),
                    "kept": len(results) - kept_before,
                }
            )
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
        title = common.clean_text(anchor.get_text(" "))
        snippet_node = node.select_one(".result__snippet")
        snippet = common.clean_text(snippet_node.get_text(" ")) if snippet_node else None
        if not url or url in seen or not _is_relevant(url, title, snippet):
            continue
        seen.add(url)

        results.append(
            _build_candidate(
                url=url,
                title=title,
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
