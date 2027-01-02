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

The Avito Serper query uses plain natural-language keywords
(``{role} {city} резюме авито``) because free Serper accounts reject ``site:``
and ``-inurl:`` operators. Employer vacancies (``/vakansii/``) and paginated
listing pages are instead filtered out strictly in Python. Requests are kept in
the minimal, standard Serper API format (``X-API-KEY`` header plus a JSON body
with ``q``/``gl``/``hl``/``num``). Comma-separated ``SERPER_API_KEY(S)`` values
are rotated automatically on 400/401/402/403/429 errors. Each query asks for up to
``num=25`` results. URL-level relevance is also strictly enforced in Python by
``_is_relevant`` BEFORE enrichment and scoring: ``/vakansii/`` pages, bare
``/resumes`` directories, bare ``/rezume`` category roots and paginated Avito
pages are always dropped; only individual resume pages are kept.
"""

import asyncio
import json
import logging
import re
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

import diagnostics
from config import SERPER_API_KEY, SERPER_API_KEYS
from parsers import common

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"
DDG_HTML_URL = "https://html.duckduckgo.com/html/"

# Every Serper query asks for up to 25 results (deeper crawl => more fresh
# candidates per board before Python-side relevance filtering trims the set).
SERPER_NUM = 25

# Root domains of all supported job / specialist boards (regional subdomains
# included): the original five plus the additional Russian resume & specialist
# sources gorodrabot.ru, careerist.ru and profi.ru targeted by query 4.
_BOARD_ROOTS = (
    "hh.ru",
    "avito.ru",
    "superjob.ru",
    "rabota.ru",
    "zarplata.ru",
    "gorodrabot.ru",
    "careerist.ru",
    "profi.ru",
)
# Every non-HH board whose genuine resume/specialist pages rarely live under a
# ``/resume/`` URL path: Avito profiles sit under ``/predlozheniya_uslug/`` or
# plain category paths, SuperJob/Rabota/Zarplata use other id schemes too, and
# GorodRabot/Careerist/Profi host candidate profiles under their own listing
# paths. For these boards relevance is decided by the Google title/snippet text,
# never by the URL path alone.
_NON_HH_BOARD_ROOTS = (
    "avito.ru",
    "superjob.ru",
    "rabota.ru",
    "zarplata.ru",
    "gorodrabot.ru",
    "careerist.ru",
    "profi.ru",
)
# Category/directory and employer pages on hh.ru — always dropped so Serper only
# ever surfaces actual candidate resumes (``/resume/<id>``, ``/rezume/``).
# Category/directory and employer/vacancy pages ? never treat as candidate resumes.
# Also ban bare listing directories like /resumes (no individual id) and Avito
# vacancy pages /vakansii/.
_EXCLUDED_PATH_MARKERS = (
    "/vakansii/",  # Avito/other vacancy listings (employer ads) - NEVER a resume
    "/vacancy/",  # employer vacancy pages
    "/vacancies/",  # employer vacancy pages
    "/resumes",  # hh.ru category/listing pages (with or without trailing slash)
    "/resume/category-",  # hh.ru category listing
    "/rezume/resumes",  # Avito listing helper paths
)
# Candidate-side markers proving the page is a real resume of a person looking
# for work (checked case-insensitively in the Google title + snippet).
_RESUME_TEXT_MARKERS = ("резюме", "ищу работу", "опыт")
# Employer job-ad markers — such results are never genuine candidate resumes.
_EMPLOYER_AD_MARKERS = ("требуется", "вакансия компании")
# URL-path equivalents used when no title/snippet text is available at all.
_EMPLOYER_PATH_MARKERS = ("/vakansii/", "/vacancy/", "/vacancies/")
# Avito category/listing URLs carry base64 filter tokens like "-ASgBAg..." while
# real individual resumes always end with a numeric item ID (_\d{7,}).
_AVITO_CATEGORY_TOKEN = "-asgbag"
_AVITO_CARD_ID_RE = re.compile(r"/rezume/[^/]*_\d{7,}/?$", re.IGNORECASE)
# Global unique item ID required on EVERY individual resume URL (any board):
# either 5+ consecutive digits or a 16+ character hex hash.
_UNIQUE_ID_RE = re.compile(r"(?:\d{5,}|[0-9a-f]{16,})", re.IGNORECASE)
_BARE_RESUME_TAIL_RE = re.compile(r"/resumes?/?(?:[?#].*)?$", re.IGNORECASE)
# Global catalog/directory title stop-list (case-insensitive, ALL job boards).
_CATALOG_TITLE_MARKERS = (
    "резюме в ",
    "резюме на должность",
    "свежие резюме",
    "поиск резюме",
    "база резюме",
    "каталог резюме",
    "объявлений о резюме",
    "найдено резюме",
    "подборка актуальных резюме",
)


def _board_root_for(host: str) -> Optional[str]:
    """Return the supported board root that ``host`` belongs to, else None."""
    for root in _BOARD_ROOTS:
        if _host_matches(host, root):
            return root
    return None


def _looks_like_resume(title: Optional[str], snippet: Optional[str]) -> bool:
    """True when a Google title/snippet reads like a genuine candidate resume.

    The combined lowercase text must mention one of the candidate markers
    (``резюме`` / ``ищу работу`` / ``опыт``) and must NOT read like an employer
    job ad (``требуется`` / ``вакансия компании``).
    """
    text = f"{title or ''} {snippet or ''}".lower()
    if any(marker in text for marker in _EMPLOYER_AD_MARKERS):
        return False
    return any(marker in text for marker in _RESUME_TEXT_MARKERS)


def _is_category_text(*texts: Optional[str]) -> bool:
    """True when a title/snippet describes a catalog/listing page on ANY board."""
    for text in texts:
        if not text:
            continue
        value = str(text).strip().lower()
        if any(m in value for m in _CATALOG_TITLE_MARKERS):
            return True
    return False


def _role_text(filters: dict[str, Any]) -> str:
    """Return the role keywords (falling back to the synonym list)."""
    keywords = " ".join(str(k) for k in (filters.get("keywords") or []))
    if not keywords:
        keywords = " ".join(str(k) for k in (filters.get("keywords_list") or []))
    return keywords.strip()


def is_pvz_role(role: Any) -> bool:
    """Case-insensitive check for ПВЗ / WB / Wildberries / Ozon / Яндекс Маркет roles."""
    return common.is_pvz_role(role)


def build_queries(filters: dict[str, Any]) -> list[tuple[str, int]]:
    """Build Serper queries targeting live resumes.

    All queries are plain natural-language keywords for free Serper accounts
    (no ``OR`` / parentheses / quotes / ``site:`` / ``-inurl:`` — Serper free tier
    answers HTTP 400 on boolean operators). PVZ filters fan out across clean
    resume-first queries for pickup-point, retail and warehouse roles. Non-PVZ
    queries are unchanged. Results are filtered in Python (``_is_pvz_relevant``
    for PVZ, ``_is_relevant`` otherwise). Each entry is ``(query, num)``.
    """
    role = _role_text(filters)
    city = str(filters.get("city") or "").strip()
    if common.is_pvz_filters(filters):
        raw = [
            f"менеджер ПВЗ резюме {city} hh",
            f"оператор ПВЗ резюме {city} hh",
            f"пункт выдачи резюме {city} авито",
            f"продавец-кассир резюме {city} superjob",
            f"кладовщик резюме {city} городработ",
        ]
        return [(re.sub(r"\s+", " ", q).strip(), SERPER_NUM) for q in raw]
    raw = [
        f"{role} {city} \u0440\u0435\u0437\u044e\u043c\u0435 hh",
        f"{role} {city} \u0440\u0435\u0437\u044e\u043c\u0435 \u0430\u0432\u0438\u0442\u043e",
        f"{role} {city} \u0440\u0435\u0437\u044e\u043c\u0435 superjob \u0440\u0430\u0431\u043e\u0442\u0430 \u0437\u0430\u0440\u043f\u043b\u0430\u0442\u0430",
        f"{role} {city} \u0440\u0435\u0437\u044e\u043c\u0435 \u0433\u043e\u0440\u043e\u0434\u0440\u0430\u0431\u043e\u0442 \u043a\u0430\u0440\u044c\u0435\u0440\u0438\u0441\u0442 \u043f\u0440\u043e\u0444\u0438",
    ]
    return [(re.sub(r"\s+", " ", q).strip(), SERPER_NUM) for q in raw]


def _host_matches(host: str, root: str) -> bool:
    """True when ``host`` is ``root`` or one of its regional subdomains.

    ``irkutsk.hh.ru``, ``www.hh.ru`` and ``hh.ru`` all match ``hh.ru``;
    ``not-hh.ru`` does not.
    """
    return host == root or host.endswith("." + root)


def _is_relevant(
    url: str,
    title: Optional[str] = None,
    snippet: Optional[str] = None,
) -> bool:
    """Accept real candidate resumes, never category/directory or vacancy pages.

    Hard bans (checked before any accept logic, across ALL boards):
    - any URL without a unique item ID in its path (5+ digits or 16+ hex chars)
    - /example/ template URLs, /resume or /resumes tails, /vakansii/ and
      /vacancy/ pages, search/catalog directories
    - Avito pagination/category URLs (?p=, -ASgBAg base64 filters, or no trailing
      numeric item ID _\\d{7,})
    - catalog/listing title/snippet markers ("Резюме в ", "Свежие резюме",
      "Поиск резюме", "База резюме", "Каталог резюме", "объявлений о резюме",
      "найдено резюме", ...)

    HH URLs must point to an individual resume (or at least not a banned listing).
    Non-HH boards are accepted based on resume-like text evidence in title/snippet.
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    full = (url or "").lower()
    root = _board_root_for(host)
    if root is None:
        return False

    combined = f"{title or ''} {snippet or ''}".strip().lower()
    if _is_category_text(title, snippet):
        return False
    if "/example/" in path or _BARE_RESUME_TAIL_RE.search(path):
        return False
    if not _UNIQUE_ID_RE.search(path):
        return False

    # Hard global bans: vacancy pages and catalog/listing directories.
    if "/vakansii/" in path or re.search(r"/vacanc(?:y|ies)(?:/|$)", path):
        return False
    if re.search(
        r"/resumes(?:/|$)|/(?:search|catalog|directory|podborka)(?:/|$)", path
    ):
        return False
    # Avito: only individual resume cards like /<city>/rezume/<slug>_<id>
    if _host_matches(host, "avito.ru"):
        if "/rezume" in path:
            # Reject paginated listing pages (?p=, &p=)
            if "?p=" in full or "&p=" in full:
                return False
            # Reject bare /rezume or /rezume/ listing roots (category pages)
            if re.search(r"/rezume/?$", path):
                return False
            # Reject category URLs with base64 filter tokens (e.g. -ASgBAg...)
            # and any path that does not end with a numeric item ID (_\d{7,}).
            if _AVITO_CATEGORY_TOKEN in full or not _AVITO_CARD_ID_RE.search(path):
                return False
            # Still reject explicit employer-ad title/snippet markers
            return not any(m in combined for m in _EMPLOYER_AD_MARKERS)
        # Non-resume Avito pages are not candidate resume cards.
        return False

    if root == "hh.ru":
        if any(marker in path for marker in _EXCLUDED_PATH_MARKERS):
            return False
        # Only individual resume pages /resume/<id>, never bare /resume or listings.
        return bool(
            re.search(
                r"/resume/(?!(?:search|resumes|list|index|category-)\b)[\w\-]{3,}",
                path,
            )
        )

    # Non-HH boards: text evidence wins whenever it is present.
    if title or snippet:
        combined = f"{title or ''} {snippet or ''}".lower()
        listing_markers = ("\u0440\u0435\u0437\u044e\u043c\u0435 \u0432", "\u043d\u0430\u0439\u0442\u0438 \u0440\u0435\u0437\u044e\u043c\u0435", "\u043f\u043e\u0434\u0431\u043e\u0440\u043a\u0430", "\u0432\u0430\u043a\u0430\u043d\u0441\u0438\u0438", "\u043a\u0430\u0442\u0430\u043b\u043e\u0433 \u0440\u0435\u0437\u044e\u043c\u0435")
        if any(marker in combined for marker in listing_markers):
            return False
        return _looks_like_resume(title, snippet)
    # No text evidence: reject obvious vacancy/listing paths.
    return not any(marker in path for marker in _EMPLOYER_PATH_MARKERS)


# Boards accepted by the relaxed PVZ search-index pre-filter (subdomains too).
_PVZ_BOARDS = (
    "hh.ru",
    "avito.ru",
    "superjob.ru",
    "gorodrabot.ru",
    "careerist.ru",
    "profi.ru",
)

# Any PVZ / retail keyword in title OR snippet suffices for PVZ — exact tokens
# from the user's role (like "ozon" or "оператор") are NOT required.
_PVZ_RETAIL_RE = re.compile(
    r"(?:пвз|пункт|выдачи|wildberries|вайлдберриз|"
    r"(?<![a-zа-яё0-9])wb(?![a-zа-яё0-9])|"
    r"ozon|озон|маркет|продавец|кассир|администратор|оператор|менеджер|кладовщик)",
    re.IGNORECASE,
)


def _is_pvz_relevant(
    url: str,
    title: Optional[str] = None,
    snippet: Optional[str] = None,
) -> bool:
    """Relaxed PVZ pre-filter for Serper / DuckDuckGo organic results.

    Accepts ANY valid individual resume URL on hh.ru, avito.ru, superjob.ru,
    gorodrabot.ru, careerist.ru or profi.ru when the title OR snippet contains
    at least one PVZ/retail keyword. This fixes ``HTTP 200, найдено 9, отобрано 0``
    where strict resume-word / URL-slug heuristics discarded real candidates.

    Still excludes employer vacancies (``/vacancy/``, ``/vacancies/``,
    ``/vakansii/``), ``/resumes/`` and other catalog/listing/search pages,
    catalog titles, and Avito category/pagination URLs.
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    full = (url or "").lower()

    if not any(_host_matches(host, root) for root in _PVZ_BOARDS):
        return False
    if (
        not path
        or "/example/" in path
        or re.search(r"/vacanc(?:y|ies)(?:/|$)", path)
        or re.search(r"/vakansii(?:/|$)", path)
        or re.search(r"/resumes(?:/|$)", path)
        or _BARE_RESUME_TAIL_RE.search(path)
        or "/resume/category-" in path
        or "/rezume/resumes" in path
        or re.search(r"/(?:search|catalog|directory|podborka)(?:/|$)", path)
        or _is_category_text(title, snippet)
    ):
        return False

    if _host_matches(host, "avito.ru"):
        if (
            not re.search(r"/rezume/[^/]+", path)
            or re.search(r"/rezume/?$", path)
            or _AVITO_CATEGORY_TOKEN in full
            or "?p=" in full
            or "&p=" in full
        ):
            return False
    elif _host_matches(host, "profi.ru"):
        # Profi hosts candidate/specialist profiles on board-specific paths.
        if len(path.strip("/")) < 3:
            return False
    elif not re.search(r"/resume/[^/?#]+", path):
        # hh.ru, superjob.ru, gorodrabot.ru, careerist.ru individual resumes.
        return False

    combined = f"{title or ''} {snippet or ''}"
    return bool(_PVZ_RETAIL_RE.search(combined))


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
    if SERPER_API_KEYS or SERPER_API_KEY:
        serper_results = await _serper_search(filters, limit)
        if serper_results:
            return serper_results[:limit]
        if trace is not None:
            trace.warn("serper", "Serper вернул 0 резюме, включаю DuckDuckGo fallback")
    elif trace is not None:
        trace.warn("serper", "SERPER_API_KEY не задан, использую DuckDuckGo fallback")

    return (await _public_search(filters, limit))[:limit]


_SERPER_KEY_INDEX = 0


def _serper_keys() -> list[str]:
    keys = list(SERPER_API_KEYS) or ([SERPER_API_KEY] if SERPER_API_KEY else [])
    return [k.strip() for k in keys if k and k.strip()]


async def _serper_query(
    session: common.aiohttp.ClientSession, query: str, num: int
) -> dict[str, Any]:
    """POST a single query to Serper and return its JSON payload.

    Supports comma-separated SERPER_API_KEY(S) rotation on 400/401/402/403/429
    errors, advancing a shared key pointer so subsequent queries skip exhausted
    keys. The request uses the minimal, standard Serper format: an ``X-API-KEY``
    header plus a JSON body containing only ``q``/``gl``/``hl``/``num``.
    """
    global _SERPER_KEY_INDEX
    keys = _serper_keys()
    if not keys:
        raise RuntimeError("SERPER_API_KEY is not configured")

    payload = {"q": query, "gl": "ru", "hl": "ru", "num": num}
    last_error: Optional[Exception] = None
    start = _SERPER_KEY_INDEX % len(keys)
    for offset in range(len(keys)):
        idx = (start + offset) % len(keys)
        key = keys[idx]
        headers = {
            "X-API-KEY": key,
            "Content-Type": "application/json",
        }
        async with session.post(SERPER_URL, headers=headers, json=payload) as resp:
            body = await resp.text()
            if resp.status == 200:
                try:
                    return json.loads(body)
                except (ValueError, TypeError) as exc:
                    logger.error("Serper returned invalid JSON: %s | body=%s", exc, body[:300])
                    raise RuntimeError(f"Serper invalid JSON: {exc}") from exc

            logger.error(
                "Serper query failed -> HTTP %s | key_index=%s | query=%r | body=%s",
                resp.status,
                idx,
                query,
                body[:500],
            )
            trace = diagnostics.get_trace()
            if trace is not None:
                trace.error(
                    "serper",
                    f"query={query!r} -> HTTP {resp.status} (key {idx + 1}/{len(keys)}): {body[:200]}",
                )

            last_error = RuntimeError(f"Serper HTTP {resp.status}")
            # Rotate on 400 (free-tier key/query rejection) and rate-limit/quota/
            # auth/payment errors; otherwise fail fast.
            if resp.status in (400, 401, 402, 403, 429):
                _SERPER_KEY_INDEX = (idx + 1) % len(keys)
                continue
            raise last_error

    if last_error is not None:
        raise last_error
    raise RuntimeError("Serper request failed")

async def _serper_search(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Query the Serper.dev Google index with all platform queries concurrently.

    Running the plain queries through ``asyncio.gather`` keeps the whole source
    at roughly one request's latency (~1.5s) instead of the sequential sum that
    previously tripped the per-source timeout.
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
    pvz_mode = common.is_pvz_filters(filters)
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
            relevant = (
                _is_pvz_relevant(url, title, snippet)
                if pvz_mode
                else _is_relevant(url, title, snippet)
            )
            if not url or url in seen or not relevant:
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
    pvz_mode = common.is_pvz_filters(filters)
    for node in soup.select(".result, .web-result"):
        anchor = node.select_one("a.result__a")
        if anchor is None:
            continue

        url = _decode_ddg_url(anchor.get("href") or "")
        if not url or url in seen:
            continue

        snippet_node = node.select_one(".result__snippet")
        snippet = common.clean_text(snippet_node.get_text(" ")) if snippet_node else None
        title = common.clean_text(anchor.get_text(" "))
        relevant = (
            _is_pvz_relevant(url, title, snippet)
            if pvz_mode
            else _is_relevant(url, title, snippet)
        )
        if not relevant:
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
