"""Aggregator.

Runs every source parser concurrently, enforces a strict per-source timeout,
deduplicates candidates by URL, and — in a single per-URL fetch — either enriches
an individual profile with its full page text or expands a resume *listing* page
into its individual candidate cards. The resulting profiles (up to
MAX_INDIVIDUAL_PROFILES) are handed to the LLM for semantic scoring and ranking.

The whole pipeline runs inside a :class:`diagnostics.DiagnosticTrace` so every
stage records its own warnings/errors for the admin black-box report.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup

import diagnostics
import llm_service
from config import MAX_RAW_RESUMES
from parsers import cities, common, hh_parser, search_api_parser
import hh_parser as _root_hh_parser
import search_api_parser as _root_search_api_parser

_PKG_ORIG_SEARCH_RESUMES = search_api_parser.search_resumes
_PKG_ORIG_HH_RESUMES = hh_parser.search_resumes
_ROOT_ORIG_SEARCH_RESUMES = _root_search_api_parser.search_resumes
_ROOT_ORIG_HH_RESUMES = _root_hh_parser.search_resumes

logger = logging.getLogger(__name__)

# Default per-source wall-clock cap. Generous enough to absorb one request retry.
PER_SOURCE_TIMEOUT = 20
# The Serper parser returns its deduplicated organic results as soon as its three
# concurrent queries finish (~1.5s with HTTP 200), so 25s is a pure safety net —
# generous enough that a slow tail never drops already-collected resumes.
SOURCE_TIMEOUTS: dict[str, int] = {
    "search_api": 25,
}
# Maximum number of unique real resumes forwarded to the LLM.
MAX_RAW_PROFILES = MAX_RAW_RESUMES
# PVZ-only pool strategy: run Serper first, top up with HH-fallback whenever fewer
# than PVZ_HH_FALLBACK_TRIGGER raw resumes come back, and keep a pool of up to
# PVZ_POOL_TARGET candidates for the LLM to choose its 3-4 strong cards from.
PVZ_HH_FALLBACK_TRIGGER = 6
PVZ_POOL_TARGET = 8

# --- Full-profile enrichment ---------------------------------------------------
# Fetch the real page for each collected URL concurrently so the LLM scores a
# full profile (experience, tenure, skills, salary, city) instead of a one-line
# snippet from the search index. All fetches run at once with a fast per-page cap,
# so enrichment finishes in ~3s total regardless of how many profiles were found.
ENRICH_TIMEOUT = 3
# Per-candidate profile text cap (1400 chars): keeps title, city, salary, status,
# age/experience, last-update year and skills/about without dumping full pages.
MAX_PROFILE_CHARS = 1400
# Cap on how many individual candidate profiles are forwarded to the LLM.
MAX_INDIVIDUAL_PROFILES = 15
# When at least this many genuine individual candidate profiles were expanded, the
# unexpanded category/batch URLs are dropped entirely so the LLM only sees people.
MIN_INDIVIDUAL_FOR_BATCH_EXCLUSION = 3
# Score given to a verified board listing kept as a fallback when a board blocks
# HTML scraping (e.g. Avito) and only the filtered city+role listing URL exists.
BOARD_BATCH_SCORE = 6
# When HTML enrichment fails (403/timeout — Render's US IP is blocked by HH),
# the candidate's Google title + snippet is all that is left. For HH.ru such a
# stub must still carry at least this many characters of real, whitespace-
# normalised candidate detail before it may be shown; thinner stubs are dropped
# rather than exposed as a blind link.
MIN_ENRICHED_CHARS = 80
# Avito, SuperJob, Rabota.ru and Zarplata.ru aggressively block direct HTML
# scraping from Render's US IP ("профиль недоступен"), so a failed fetch there
# says nothing about the candidate's quality. Their genuine Google resume snippets
# are preserved with a much lower bar — at least this many characters — so these
# boards never silently drop their whole yield while HH.ru profiles enrich fine.
BLOCKED_BOARD_MIN_SNIPPET_CHARS = 35
# Root domains of the boards known to block direct HTML fetching from cloud IPs.
_BLOCKED_BOARD_ROOTS = ("avito.ru", "superjob.ru", "rabota.ru", "zarplata.ru")

# --- Recency / zombie-resume filtering ----------------------------------------
# A resume whose last activity/update year is older than
# ``current_year - STALE_YEAR_LOOKBACK`` is treated as a "zombie" and dropped.
# The window is derived from the server clock (datetime.now(timezone.utc).year) so
# the rule rolls forward automatically every year — in late 2026 / early 2027 it
# keeps 2025-2027 activity and drops 2015-2024 zombie resumes, and in 2027 it
# keeps 2026-2028 without any code change.
STALE_YEAR_LOOKBACK = 1
# Strict max age (days) for parsed calendar dates (e.g. careerist.ru "от 03 Сентября 2024").
MAX_RESUME_AGE_DAYS = 540  # ~18 months
# Activity/update markers on resume pages. hh.ru mixes regular spaces, non-breaking
# spaces (\xa0 / &nbsp;) and sometimes no separator at all ("Обновлено19.08.2016"),
# so whitespace is normalised before matching and the explicit date patterns below
# capture the year directly — a non-breaking-space date is never mistaken for an
# undated (always-fresh) profile.
#   "Обновлено 19.08.2016" / "Обновлено\xa019.08.2016" -> 2016
_UPDATED_DATE_RE = re.compile(
    r"(обновлен[оа]?)\s*:?\s*\d{1,2}\.\d{1,2}\.(20\d{2})", re.IGNORECASE
)
#   "Был 2 июня 2020" / "Была на сайте 12.05.2023" -> year within ~40 chars
_WAS_YEAR_RE = re.compile(r"(был[аи]?)\s+.{0,40}?(20\d{2})", re.IGNORECASE)
# Generic fallback: any activity lead word paired with a nearby 4-digit year.
_ACTIVITY_LEAD_RE = re.compile(
    r"\b(был[аи]?|обновлен[оа]?|размещен[оа]?|опубликован[оа]?|от)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_RU_MONTHS = {
    "января": 1, "январь": 1,
    "февраля": 2, "февраль": 2,
    "марта": 3, "март": 3,
    "апреля": 4, "апрель": 4,
    "мая": 5, "май": 5,
    "июня": 6, "июнь": 6,
    "июля": 7, "июль": 7,
    "августа": 8, "август": 8,
    "сентября": 9, "сентябрь": 9,
    "октября": 10, "октябрь": 10,
    "ноября": 11, "ноябрь": 11,
    "декабря": 12, "декабрь": 12,
}
# Explicit calendar dates: "от 03 Сентября 2024", "обновлено 13 мая 2024".
_DATED_ACTIVITY_RE = re.compile(
    r"(?:от|обновлен[оа]?|размещен[оа]?|опубликован[оа]?|"
    r"дата\s+(?:публикации|обновления)|был[аи]?\s+на\s+сайте)\s*:?\s*"
    r"(?P<day>\d{1,2})\s+(?P<month>[а-яё]+)\s+(?P<year>20\d{2})",
    re.IGNORECASE,
)

# --- Listing-page expansion ----------------------------------------------------
# Many index hits are resume *listing/search* pages (e.g. hh.ru/search/resume,
# superjob/rabota/zarplata resume listings) rather than a single profile. Such
# pages are parsed into their individual candidate cards so a serper hit is never
# silently dropped just because it points at a listing.
_RESUME_PATH_RE = re.compile(
    # Individual resume pages: /resume/<id> (hh, superjob, etc.) or Avito
    # /<city>/rezume/<slug>_<numeric_id> (never bare /rezume, category filters
    # like -ASgBAg..., search, list, etc.).
    r"(?:/resume/(?!(?:search|resumes|list|index)\b)|/rezume/(?!\?(?:$|[^0-9])|search\b|resumes\b|list\b|index\b)[A-Za-z0-9_\-]*_\d{7,}/?)",
    re.IGNORECASE,
)
# Global unique item ID required on EVERY individual resume URL (any board):
# either 5+ consecutive digits or a 16+ character hex hash.
_UNIQUE_ID_RE = re.compile(r"(?:\d{5,}|[0-9a-f]{16,})", re.IGNORECASE)
_BARE_RESUME_TAIL_RE = re.compile(r"/resumes?/?(?:[?#].*)?$", re.IGNORECASE)
# Catalog/directory title stop-list (case-insensitive, across ALL job boards).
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
# Avito category/listing URLs carry base64 filter tokens (e.g. "-ASgBAg...").
_AVITO_CATEGORY_TOKEN = "-asgbag"
_AVITO_CARD_ID_RE = re.compile(r"/rezume/[^/]*_\d{7,}/?$", re.IGNORECASE)
_AGE_RE = re.compile(r"(\d{2})\s*(?:год|года|лет)")
_SALARY_RE = re.compile(r"(\d[\d\s\u00a0]{2,})\s*(?:₽|руб)", re.IGNORECASE)
_EXPERIENCE_RE = re.compile(
    r"опыт\s*(?:работы)?\s*[:\-]?\s*(\d{1,2})\s*(?:год|года|лет)", re.IGNORECASE
)
# "Опыт работы 5 лет 3 месяца" (years, optionally followed by months).
_EXPERIENCE_TOTAL_RE = re.compile(
    r"опыт\s+работы[^0-9]{0,25}(\d{1,2})\s*(?:год|года|лет|г\.)"
    r"(?:[^0-9]{0,12}(\d{1,2})\s*мес)?",
    re.IGNORECASE,
)
# Months-only tenure, e.g. "Опыт работы 8 месяцев".
_EXPERIENCE_MONTHS_RE = re.compile(
    r"опыт\s+работы[^0-9]{0,25}(\d{1,2})\s*мес", re.IGNORECASE
)
# hh.ru experience blocks (search-result summary + full resume block).
_EXPERIENCE_QA_MARKERS = (
    "resume-block-experience",
    "resume-serp__resume_experience-sum",
)
# Candidates who explicitly state they are not job-hunting are dropped before
# scoring so inactive people never reach the business owner's shortlist.
_INACTIVE_MARKER = "не ищет работу"
_LISTING_PATH_MARKERS = (
    "/search/resume",
    "/resume/search",
    # hh.ru category resume pages, e.g. chelyabinsk.hh.ru/resumes/buhgalter-...
    "/resumes",
    "/rezume",  # Avito resume listing (e.g. /krasnoyarsk/rezume?q=...)
    "/podborka",
)
_CARD_CONTAINER_TAGS = ("li", "article", "div", "section")
# Boilerplate tags dropped before extracting readable resume text.
_STRIP_TAGS = ("script", "style", "noscript", "svg", "header", "footer", "nav")

ParserCallable = Callable[[dict[str, Any], int], Awaitable[list[dict[str, Any]]]]

# Sources are merged in this exact order. The Serper-backed ``search_api``
# source actually searched ``{role} {city}`` across all five boards, so its
# resumes are added FIRST and fill the budget before the generic ``hh``
# fallback — a large HH batch can therefore never push Serper's resumes out of
# the combined list.
_SOURCES: list[tuple[str, ParserCallable]] = [
    ("search_api", search_api_parser.search_resumes),
    ("hh", hh_parser.search_resumes),
]


@dataclass
class AggregationResult:
    """Outcome of a multi-source search.

    Attributes:
        candidates: scored, ranked candidates ready for the UI (Top 4).
        raw_count: number of unique real resumes collected across sources.
        relevant_count: number of resumes forwarded to the LLM for scoring.
        sources: source badges that returned at least one resume.
    """

    candidates: list[dict[str, Any]] = field(default_factory=list)
    raw_count: int = 0
    relevant_count: int = 0
    sources: list[str] = field(default_factory=list)
    trace: Optional[diagnostics.DiagnosticTrace] = None


def extract_profile_text(html: str, limit: Optional[int] = MAX_PROFILE_CHARS) -> str:
    """Extract clean, readable text from a resume page (bounded length).

    Pass ``limit=None`` to get the FULL page text — used to scan the whole page
    for markers such as "не ищет работу" and the activity date *before* the
    1400-char truncation, so nothing past the cut-off is ever missed.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_STRIP_TAGS):
        tag.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
    return text if limit is None else text[:limit]


def _is_inactive(*texts: Any) -> bool:
    """True when any of the given texts says the candidate is not job-hunting.

    Text is whitespace-normalised first (``\\xa0`` / ``&nbsp;`` -> space) so a
    marker such as ``"не\\xa0ищет\\xa0работу"`` is still caught.
    """
    return any(
        _INACTIVE_MARKER in _normalise_activity_text(t).lower() for t in texts if t
    )


def _is_category_result_text(*texts: Any) -> bool:
    """True when a title/name/snippet describes a catalog/listing page on ANY board."""
    for text in texts:
        if not text:
            continue
        value = _normalise_activity_text(text).strip().lower()
        if any(marker in value for marker in _CATALOG_TITLE_MARKERS):
            return True
    return False


def _candidate_detail_chars(item: dict[str, Any]) -> int:
    """Count the real, whitespace-normalised characters of a snippet-only stub.

    Used when HTML enrichment failed: only the search title and snippet are left.
    Both are whitespace-normalised (``\\xa0`` / ``&nbsp;`` -> space) and measured,
    so a stub that carries almost no real candidate detail can be dropped instead
    of being shown to the user as a blind link.
    """
    return len(
        _normalise_activity_text(
            " ".join(str(item.get(field) or "") for field in ("title", "about"))
        )
    )


def _is_blocked_board_url(url: str) -> bool:
    """True for Avito / SuperJob / Rabota.ru / Zarplata.ru URLs (any subdomain).

    These four boards block direct HTML scraping from Render's US IP, so a failed
    profile fetch there is expected and must never drop the candidate as long as
    its Google title + snippet look like a genuine resume.
    """
    host = (urlparse(url or "").hostname or "").lower()
    return any(
        host == root or host.endswith("." + root) for root in _BLOCKED_BOARD_ROOTS
    )


# Years before this one are treated as stale zombie evidence in a snippet-only
# stub regardless of the server clock (a 2010-2024 date in a Google snippet means
# the resume has not been touched in years). Combined with the dynamic
# ``current_year - STALE_YEAR_LOOKBACK`` window below this also covers future
# years once the clock moves past 2025.
_STALE_SNIPPET_YEAR_CEILING = 2025


def _snippet_has_stale_year(text: Any) -> bool:
    """True when a snippet-only stub mentions an activity/update year <= 2024.

    Only years attached to an explicit activity marker ("обновлено", "был(а) на
    сайте", "размещено", "активно с") count — plain work-history ranges such as
    "опыт работы 2018-2024" are normal for fresh candidates and must not drop
    them, so the marker's numeric tail (day/month) is skipped before the 4-digit
    year is read. The threshold rolls forward with the server clock so the rule
    stays equivalent to the full-page zombie filter (``current_year -
    STALE_YEAR_LOOKBACK``).
    """
    normalized = _normalise_activity_text(text).lower()
    if not normalized:
        return False
    cutoff = min(
        _STALE_SNIPPET_YEAR_CEILING,
        datetime.now(timezone.utc).year - STALE_YEAR_LOOKBACK,
    )
    for match in re.finditer(
        r"(обновлен[оа]?|был[аи]?\s+.{0,25}?на\s+сай\w+|размещен[оа]?|активн\w*)"
        r"[^0-9]{0,16}(?:\d{1,2}\.\d{1,2}\.)?(20\d{2})",
        normalized,
    ):
        if int(match.group(1)) < cutoff:
            return True
    return False


# Minimum snippet length for a PVZ-role stub that explicitly mentions PVZ/WB/Ozon
# in its snippet/body (relaxed bar so snippet-only PVZ evidence is not dropped).
MIN_PVZ_SNIPPET_CHARS = 20


def _stub_survives_failed_enrichment(
    item: dict[str, Any], filters: Optional[dict[str, Any]] = None
) -> bool:
    """Decide whether a snippet-only stub may reach the LLM after a failed fetch.

    * listing/category URLs are still dropped (never a blind listing link);
    * inactive candidates ("не ищет работу") are dropped everywhere;
    * for PVZ roles ONLY, title-only matching is relaxed: a candidate whose
      snippet/body mentions ПВЗ / Wildberries / Ozon / Яндекс Маркет etc. is kept
      with ``MIN_PVZ_SNIPPET_CHARS`` characters even if its title is
      "Продавец-кассир", "Администратор" or "Менеджер по работе с клиентами";
    * for the four boards that block direct HTML (Avito/SuperJob/Rabota/Zarplata)
      the Google title + snippet is preserved whenever it carries at least
      ``BLOCKED_BOARD_MIN_SNIPPET_CHARS`` characters and shows no stale activity
      year — these candidates would otherwise ALL vanish because their pages can
      never be fetched from a cloud IP;
    * every other non-PVZ case keeps the stricter ``MIN_ENRICHED_CHARS`` bar.
    """
    url = str(item.get("resume_url") or "")
    if is_listing_url(url):
        return False
    text = _normalise_activity_text(
        " ".join(str(item.get(field) or "") for field in ("title", "about"))
    ).lower()
    if _INACTIVE_MARKER in text:
        return False
    is_pvz = filters is not None and common.is_pvz_filters(filters)
    if not is_pvz and _snippet_has_stale_year(text):
        return False
    if filters is not None and common.is_pvz_filters(filters):
        if not _passes_pvz_strict(item, filters):
            return False
        if common.is_pvz_profile_match(item.get("title"), item.get("about")):
            return _candidate_detail_chars(item) >= MIN_PVZ_SNIPPET_CHARS
    if _is_blocked_board_url(url):
        if _candidate_detail_chars(item) < BLOCKED_BOARD_MIN_SNIPPET_CHARS:
            return False
        return True
    if _candidate_detail_chars(item) < MIN_ENRICHED_CHARS:
        return False
    return True


_RELOCATION_RE = re.compile(
    r"(готов[а]?\s+к\s+переезду|переезд[ауе]?|релокац|relocat|готов[а]?\s+переехать|рассматрива\w+\s+переезд)",
    re.IGNORECASE,
)


def _is_geographically_valid(
    item: dict[str, Any], filters: dict[str, Any]
) -> bool:
    """Check if a candidate actually lives in the requested city/region.

    Strict rules:
    - Keep candidates whose actual residence is the target city or a nearby
      town/suburb within the SAME oblast/krai/republic (e.g. suburbs of Irkutsk
      or Krasnoyarsk).
    - Drop candidates whose actual residence is a distant city/region (e.g.
      Moscow or Kaliningrad when searching for Irkutsk/Krasnoyarsk), even if
      they say "ready to relocate" (including when the target city is not named).
    - Never trust a parser-stamped ``city`` field equal to the target city blindly:
      always cross-check the profile/snippet text for a distant residence city.
    """
    target_city = filters.get("city")
    if not target_city:
        return True
    if common.is_pvz_filters(filters):
        return common.is_pvz_geographically_valid(item, target_city)

    text = _normalise_activity_text(
        " ".join(
            str(item.get(field) or "")
            for field in ("title", "about", "location", "city_text")
        )
    )
    lowered = text.lower()
    candidate_city = (item.get("city") or "").strip() or None
    residence_city = cities.extract_residence_city(text)

    # 1. Explicit residence found in the profile/snippet text is the strongest signal.
    if residence_city:
        return cities.is_same_region_or_suburb(target_city, residence_city)

    # 2. Structured city field that differs from target city is real candidate data
    #    (e.g. HH API area.name) — verify it is local/same-region, never distant.
    target_canon = cities._canonical(target_city)
    if candidate_city and cities._canonical(candidate_city) != target_canon:
        return cities.is_same_region_or_suburb(target_city, candidate_city)

    # 3. Here candidate_city is empty or equal to target_city. Note that Serper and
    #    HH-web parsers stamp item["city"] = target city on every hit, so inspect
    #    the actual snippet/title text. Ignore relocation-destination mentions
    #    ("готов к переезду в Иркутск") as proof of local residence.
    mentioned = cities.extract_all_cities(text, exclude_relocation_targets=True)
    local_mentions = [
        c for c in mentioned if cities.is_same_region_or_suburb(target_city, c)
    ]
    distant_mentions = [
        c for c in mentioned if not cities.is_same_region_or_suburb(target_city, c)
    ]

    # Candidate mentions a distant city and no non-relocation local city anywhere:
    # e.g. "Москва, готов к переезду в Иркутск" or "Калининград. Готов к переезду" -> drop.
    if distant_mentions and not local_mentions:
        return False

    # Pure relocation claim without local residence proof and without a structured
    # city field -> unknown actual residence, drop conservatively.
    if _RELOCATION_RE.search(lowered) and not local_mentions and not candidate_city:
        return False

    return True


_PVZ_STATUS_RE = re.compile(
    r"(активно\s+ищет\s+работу|ищет\s+работу|рассматривает\s+предложения|"
    r"готов\s+к\s+работе|не\s+ищет\s+работу)",
    re.IGNORECASE,
)


def _status_from_text(text: str) -> Optional[str]:
    """Extract a short job-search status token from profile text, if present."""
    match = _PVZ_STATUS_RE.search(_normalise_activity_text(text))
    return match.group(1).capitalize() if match else None


def _passes_pvz_strict(item: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Strict PVZ role-fit, anti-garbage, budget, age, freshness and level gate.

    Applied to both snippet-only stubs and enriched profiles before they reach
    the LLM. Non-PVZ searches never call this helper.
    """
    if not common.is_pvz_filters(filters):
        return True
    if common.has_pvz_garbage_markers(item):
        return False
    if _is_inactive(item.get("title"), item.get("about")):
        return False
    if not common.is_pvz_role_eligible(item):
        return False
    if not _is_geographically_valid(item, filters):
        return False
    if common.candidate_is_under_18(item):
        return False
    if not common.pvz_salary_within_budget(item, filters):
        return False
    if common.is_pvz_stale(item):
        return False
    if llm_service.is_overqualified(item):
        return False
    if common.is_pvz_filler(item):
        return False
    return True


def _experience_from_text(text: str) -> Optional[str]:
    """Pull a compact tenure block out of plain card/profile text."""
    match = _EXPERIENCE_TOTAL_RE.search(text or "")
    if match:
        block = f"Опыт работы: {match.group(1)} г."
        if match.group(2):
            block += f" {match.group(2)} мес."
        return block
    match = _EXPERIENCE_MONTHS_RE.search(text or "")
    if match:
        return f"Опыт работы: {match.group(1)} мес."
    return None


def extract_experience_block(html: str) -> Optional[str]:
    """Extract the "Опыт работы" block from a resume/listing HTML page.

    Prefers the hh.ru ``data-qa`` experience blocks (which also carry the last job
    title/company), then falls back to a plain-text tenure regex.
    """
    soup = BeautifulSoup(html, "lxml")
    for marker in _EXPERIENCE_QA_MARKERS:
        node = soup.find(attrs={"data-qa": marker})
        if node:
            text = re.sub(r"\s+", " ", node.get_text(" ")).strip()
            if text:
                return text[:150]
    return _experience_from_text(re.sub(r"\s+", " ", soup.get_text(" ")))


def _normalise_activity_text(text: Any) -> str:
    """Collapse whitespace and decode non-breaking spaces/entities.

    hh.ru interleaves regular spaces, ``\\xa0`` and ``&nbsp;`` (sometimes with no
    separator at all), so both the entity and the character are turned into a
    plain space before any date matching.
    """
    return re.sub(
        r"\s+", " ", str(text or "").replace("\xa0", " ").replace("&nbsp;", " ")
    ).strip()


def _parse_dated_activity(text: str) -> Optional[datetime]:
    """Parse an explicit calendar activity date (e.g. careerist 'от 03 Сентября 2024')."""
    if not text:
        return None
    normalized = _normalise_activity_text(text)
    best: Optional[datetime] = None
    for match in _DATED_ACTIVITY_RE.finditer(normalized):
        month = _RU_MONTHS.get(match.group("month").lower())
        if not month:
            continue
        try:
            dt = datetime(
                int(match.group("year")),
                month,
                int(match.group("day")),
                tzinfo=timezone.utc,
            )
        except ValueError:
            continue
        if best is None or dt > best:
            best = dt
    return best


def extract_activity(text: str) -> Optional[tuple[int, str]]:
    """Return (year, label) of the latest resume activity/update, if any.

    Handles "Обновлено DD.MM.YYYY", "Был(а) ... YYYY", and explicit calendar
    dates like careerist.ru "от 03 Сентября 2024". Whitespace/nbsp is normalized
    before matching. Returns None only when no year can be found at all.
    """
    if not text:
        return None
    normalized = _normalise_activity_text(text)
    found: list[tuple[int, str]] = []
    for match in _UPDATED_DATE_RE.finditer(normalized):
        found.append((int(match.group(2)), match.group(1)))
    for match in _DATED_ACTIVITY_RE.finditer(normalized):
        found.append((int(match.group("year")), "??"))
    for match in _WAS_YEAR_RE.finditer(normalized):
        found.append((int(match.group(2)), match.group(1)))
    if not found:
        # Fallback: any activity lead word paired with a nearby year.
        for match in _ACTIVITY_LEAD_RE.finditer(normalized):
            window = normalized[match.start(): match.start() + 48]
            year_match = _YEAR_RE.search(window)
            if year_match:
                found.append((int(year_match.group(1)), match.group(1)))
    if not found:
        return None
    return max(found, key=lambda pair: pair[0])


def _activity_token(activity: Optional[tuple[int, str]]) -> Optional[str]:
    """Render an activity tuple as a compact summary token, e.g. 'Обновлено 2024'."""
    if not activity:
        return None
    year, label = activity
    return f"{label.capitalize()} {year}"


def _is_stale(year: Optional[int], current_year: int) -> bool:
    """True when a *known* activity year is older than the freshness window."""
    return year is not None and year < current_year - STALE_YEAR_LOOKBACK


def _is_stale_by_date(text: str, now: datetime) -> bool:
    """True when an explicit calendar activity date is older than MAX_RESUME_AGE_DAYS.

    Used for sources like careerist.ru that expose "от DD Месяц YYYY". A date
    newer than the cutoff (or no parseable date) is not considered stale here;
    the year-based zombie filter still applies as a fallback.
    """
    dt = _parse_dated_activity(text)
    if dt is None:
        return False
    age_days = (now - dt).days
    return age_days > MAX_RESUME_AGE_DAYS


def _build_summary(
    title: Optional[str],
    age: Optional[int],
    salary: Optional[int],
    experience_block: Optional[str],
    body: Optional[str],
    limit: int = MAX_PROFILE_CHARS,
    activity: Optional[str] = None,
    city: Optional[str] = None,
    status: Optional[str] = None,
    skills: Optional[list[Any]] = None,
) -> Optional[str]:
    """Build a compact essential-fields summary capped at ``limit`` (1400 chars).

    Essential fields (title, city, salary, status, age, experience, last-updated
    year/token, skills) are hoisted to the top so a long page body can never
    truncate them away; skills/about/body text follows and is cut at 1400 chars.
    """
    head = []
    if title:
        head.append(str(title).strip())
    if city:
        head.append(f"г. {str(city).strip()}")
    if salary:
        head.append(f"{salary} ₽")
    if status:
        head.append(str(status).strip())
    if age:
        head.append(f"{age} лет")
    if experience_block:
        head.append(str(experience_block).strip())
    if activity:
        head.append(str(activity).strip())
    clean_skills = [str(s).strip() for s in (skills or []) if str(s or "").strip()]
    if clean_skills:
        head.append("Навыки: " + ", ".join(clean_skills[:15]))
    prefix = ". ".join(part for part in head if part)
    rest = re.sub(r"\s+", " ", str(body or "")).strip()
    combined = f"{prefix}. {rest}".strip() if rest else prefix
    combined = combined.strip()
    return combined[:limit] if combined else None


async def _fetch_page_html(
    session: aiohttp.ClientSession, url: str
) -> Optional[str]:
    """Fetch one page (resume or listing) and return its raw HTML (3s cap)."""
    try:
        async with session.get(
            url, timeout=aiohttp.ClientTimeout(total=ENRICH_TIMEOUT)
        ) as resp:
            if resp.status != 200:
                logger.debug("Profile fetch %s -> HTTP %s", url, resp.status)
                return None
            return await resp.text(errors="ignore")
    except Exception as exc:  # noqa: BLE001 - enrichment is best-effort
        logger.debug("Profile fetch failed for %s: %s", url, exc)
        return None


_BANNED_URL_PATH_RE = re.compile(
    r"/vakansii(?:/|$)|/vacanc(?:y|ies)(?:/|$)|/resumes(?:/|$)|/resume/?$|/rezume/?$|"
    r"/example/|/(?:search|catalog|directory|podborka)(?:/|$)",
    re.IGNORECASE,
)


def is_banned_listing_or_vacancy_url(url: str) -> bool:
    """True for ANY catalog/listing/vacancy URL lacking a unique resume ID.

    Applied globally across all boards BEFORE enrichment and BEFORE LLM scoring.
    Rejects /example/ templates, /resume or /resumes tails, /vakansii/ and
    /vacancy/ pages, search/catalog directories, Avito "-ASgBAg..." category URLs
    and any URL without a unique numeric (5+ digits) or hex (16+ chars) item ID.
    """
    parsed = urlparse(url or "")
    path = (parsed.path or "").lower()
    full = (url or "").lower()
    if "/example/" in path or _BARE_RESUME_TAIL_RE.search(path):
        return True
    if _BANNED_URL_PATH_RE.search(path):
        return True
    if not _UNIQUE_ID_RE.search(path):
        return True
    if "avito.ru" in (parsed.hostname or "").lower():
        if _AVITO_CATEGORY_TOKEN in full:
            return True
        if ("?p=" in full or "&p=" in full) and "/rezume" in path:
            return True
        if "/rezume" in path and not _AVITO_CARD_ID_RE.search(path):
            return True
    return False


def is_individual_url(url: str) -> bool:
    """True only for an individual resume URL with a unique item ID (any board)."""
    parsed = urlparse(url or "")
    path = (parsed.path or "").lower()
    if not path or "/example/" in path or _BARE_RESUME_TAIL_RE.search(path):
        return False
    if is_banned_listing_or_vacancy_url(url):
        return False
    return bool(_UNIQUE_ID_RE.search(path))


def is_listing_url(url: str) -> bool:
    """True when the URL looks like a resume listing/search page (no resume id)."""
    if is_banned_listing_or_vacancy_url(url):
        return True
    if is_individual_url(url):
        return False
    path = urlparse(url or "").path.lower()
    return any(marker in path for marker in _LISTING_PATH_MARKERS)


def _card_container(anchor: Any) -> Any:
    """Return the nearest plausible candidate-card container for an anchor."""
    node = anchor
    for _ in range(5):
        parent = node.parent
        if parent is None or getattr(parent, "name", None) in (None, "[document]"):
            break
        if parent.name in _CARD_CONTAINER_TAGS and len(parent.get_text(" ")) >= 40:
            return parent
        node = parent
    return anchor


def parse_listing_cards(html: str, base_url: str) -> list[dict[str, Any]]:
    """Parse individual candidate cards out of a resume listing/search page.

    For every ``/resume/<id>`` link the card around it is mined for the
    candidate's individual resume URL, title, age, experience, salary and a short
    snippet, so a listing page expands into separate candidate items.
    """
    soup = BeautifulSoup(html, "lxml")
    cards: list[dict[str, Any]] = []
    seen: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        href_path = urlparse(href).path.lower()
        if (
            "/example/" in href_path
            or not _UNIQUE_ID_RE.search(href_path)
            or not _RESUME_PATH_RE.search(href_path)
        ):
            continue
        url = urljoin(base_url, href).split("?")[0].split("#")[0]
        if not url or url in seen:
            continue
        seen.add(url)

        container = _card_container(anchor)
        text = re.sub(r"\s+", " ", container.get_text(" ")).strip()
        label = common.clean_text(anchor.get_text(" ")) or ""
        name, title = common.split_name_and_title(label)

        # Inactive candidates ("не ищет работу") are dropped before scoring.
        if _is_inactive(text, label):
            continue

        age = None
        match = _AGE_RE.search(text)
        if match:
            age = int(match.group(1))

        salary = None
        match = _SALARY_RE.search(text)
        if match:
            salary = common.to_int(match.group(1))

        experience_years = None
        match = _EXPERIENCE_RE.search(text)
        if match:
            experience_years = int(match.group(1))

        summary = _build_summary(
            title or common.clean_text(label),
            age,
            salary,
            _experience_from_text(text),
            text,
        )

        cards.append(
            {
                "id": common.make_id(url),
                "name": name or "Кандидат",
                "title": title or common.clean_text(label) or "Резюме",
                "age": age,
                "city": None,
                "salary": salary,
                "experience_years": experience_years,
                "skills": [],
                "about": summary,
                "resume_url": url,
                "source": common.source_badge(url),
            }
        )
    return cards


def _board_batch(item: dict[str, Any], filters: dict[str, Any]) -> dict[str, Any]:
    """Keep an unexpandable board listing URL as a verified batch entry (score 6).

    Used when a board such as Avito blocks HTML scraping and only its filtered
    city+role resume listing URL is available, so the search never returns 0
    results while real listings exist.
    """
    url = str(item.get("resume_url") or "")
    badge = common.source_badge(url)
    role = " ".join(str(k) for k in (filters.get("keywords") or [])).strip() or "специалист"
    city = str(filters.get("city") or "Россия").strip() or "Россия"
    return {
        "id": item.get("id") or common.make_id(url),
        "name": "Подборка резюме",
        "title": f"Подборка актуальных резюме: {role} ({city}) — {badge}",
        "city": city,
        "salary": None,
        "experience_years": None,
        "skills": [],
        "about": (
            f"Проверенная подборка актуальных резюме на {badge} по запросу «{role}» "
            f"в городе {city}. HTML площадки защищён от авторазбора, поэтому откройте "
            "ссылку, чтобы увидеть живые анкеты."
        )[:MAX_PROFILE_CHARS],
        "resume_url": url,
        "source": badge,
        "is_board_batch": True,
        "score_hint": BOARD_BATCH_SCORE,
    }


def _prioritise_profiles(
    resolved: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Put genuine individual candidates first, drop all category/batch URLs.

    Individual profiles (``is_individual_url == True``) are the only candidates
    that reach the LLM. Unexpanded category/batch/listing URLs are COMPLETELY
    BANNED - a paying business wants vetted people, not search-page links like
    "Резюме Бариста в Хабаровске — Найдено 413 резюме".

    If a listing URL cannot be unpacked into individual candidate cards, it is
    dropped entirely. Only individual candidate profiles may be scored and
    delivered.
    """
    individuals = [
        c for c in resolved if is_individual_url(str(c.get("resume_url") or ""))
    ]
    # All batch/listing URLs are dropped - never returned as candidates
    return individuals


def _drop_stale(
    candidates: list[dict[str, Any]], current_year: int
) -> list[dict[str, Any]]:
    """Permanently drop zombie resumes older than ``current_year - STALE_YEAR_LOOKBACK``.

    A candidate whose (known) last activity/update year is older than
    ``current_year - STALE_YEAR_LOOKBACK`` is removed for good — there is NO
    safety fallback, so 2020-2024 zombie resumes are never resurrected into the
    shortlist even when that leaves fewer (or zero) candidates. Profiles with no
    parsed date are left untouched, since they cannot be proven stale.
    """
    return [
        c for c in candidates if not _is_stale(c.get("last_active_year"), current_year)
    ]


async def resolve_profiles(
    items: list[dict[str, Any]], filters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Expand listing pages into individual candidates and enrich single profiles.

    Every collected URL is fetched once:
      * an individual resume page → its full text replaces the snippet (and the
        page is scanned for the "не ищет работу" marker and the activity date
        BEFORE the 350-char truncation);
      * a fetched listing/search page with candidate cards → expanded into
        separate candidate items;
      * a fetched listing page with no parseable cards → kept as a last-resort
        board batch entry;
      * a URL whose HTML fetch fails (403/timeout — Render's US IP is blocked by
        HH) → a category/listing URL is always dropped; for the four boards that
        block direct scraping from cloud IPs (Avito/SuperJob/Rabota.ru/
        Zarplata.ru) the candidate is NEVER dropped — its Google title + snippet
        are preserved (>= BLOCKED_BOARD_MIN_SNIPPET_CHARS characters, no "не
        ищет работу" marker, no stale activity year) so llm_service can score it
        alongside HH.ru candidates; other boards keep the stricter
        MIN_ENRICHED_CHARS bar.

    After enrichment every candidate is whitespace-normalised and re-checked for
    the "не ищет работу" marker and a stale (zombie) activity year, so a
    failed-enrichment stub can never smuggle an inactive or 2020 profile through.

    One fetch per URL keeps listing expansion + enrichment to a single round trip,
    and at most MAX_INDIVIDUAL_PROFILES profiles are returned.
    """
    trace = diagnostics.get_trace()
    raw_items = items[:MAX_RAW_PROFILES]
    # Source catalog/listing URLs must NEVER survive expansion as candidates.
    batch_source_urls = {
        str(item.get("resume_url") or "")
        for item in raw_items
        if not is_individual_url(str(item.get("resume_url") or ""))
    }
    pvz_mode = common.is_pvz_filters(filters)

    def _prefetch_pvz_ok(item: dict[str, Any]) -> bool:
        if not pvz_mode:
            return True
        if common.has_pvz_garbage_markers(item) or _is_inactive(item.get("title"), item.get("about")):
            return False
        if common.has_pvz_unrelated_role(item):
            return False
        if common.candidate_is_under_18(item) or not common.pvz_salary_within_budget(item, filters):
            return False
        if common.is_pvz_stale(item) or llm_service.is_overqualified(item):
            return False
        return True

    targets = [
        item
        for item in raw_items
        if item.get("resume_url")
        and not is_banned_listing_or_vacancy_url(str(item["resume_url"]))
        and not is_listing_url(str(item["resume_url"]))
        and not _is_category_result_text(
            item.get("title"), item.get("name"), item.get("about")
        )
        and _is_geographically_valid(item, filters)
        and _prefetch_pvz_ok(item)
    ]
    if not targets:
        return []

    session = common.new_session()
    try:
        pages = await asyncio.gather(
            *(_fetch_page_html(session, str(item["resume_url"])) for item in targets),
            return_exceptions=True,
        )
    finally:
        await session.close()

    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_person_keys: set[tuple] = set()

    def _add(candidate: dict[str, Any]) -> None:
        url = candidate.get("resume_url")
        if (
            not url
            or url in seen
            or str(url) in batch_source_urls
            or is_banned_listing_or_vacancy_url(str(url))
            or is_listing_url(str(url))
            or _is_category_result_text(
                candidate.get("title"), candidate.get("name"), candidate.get("about")
            )
        ):
            return
        if pvz_mode:
            if not _is_geographically_valid(candidate, filters) or not _passes_pvz_strict(candidate, filters):
                return
            person_keys = common.candidate_dedup_keys(candidate)
            if person_keys and (person_keys & seen_person_keys):
                return
            seen_person_keys.update(person_keys)
        seen.add(url)
        resolved.append(candidate)

    for item, page in zip(targets, pages):
        url = str(item.get("resume_url"))
        if isinstance(page, BaseException):
            logger.debug("Page fetch error for %s: %s", url, page)
            page = None

        if page is None:
            # HTML enrichment failed (Render's US IP is blocked by HH, or a
            # timeout). A category/listing URL is always dropped. For the four
            # boards that block direct scraping from cloud IPs (Avito/SuperJob/
            # Rabota.ru/Zarplata.ru) the candidate is NEVER dropped: its Google
            # title + snippet are preserved so llm_service can still score it
            # alongside HH.ru candidates (>= 35 chars, not "не ищет работу", no
            # stale activity year). Other boards keep the stricter detail bar.
            if trace:
                trace.enrich_fail += 1
            if not _stub_survives_failed_enrichment(item, filters):
                if trace:
                    trace.warn(
                        "enrich",
                        f"профиль недоступен, сниппет без деталей — пропущено: {url}",
                    )
                continue
            snippet = _normalise_activity_text(item.get("about"))
            if snippet:
                item = {**item, "about": snippet}
            if trace:
                trace.warn(
                    "enrich",
                    f"профиль недоступен, оставлены данные сниппета: {url}",
                )
            _add(item)
            continue

        if is_individual_url(url):
            # Scan the FULL page text (before the 1400-char truncation) so a
            # "не ищет работу" marker anywhere on the page drops the candidate,
            # and the activity date is read even when it sits past char 1400.
            full_text = extract_profile_text(page, limit=None)
            if _is_inactive(item.get("title"), item.get("about"), full_text):
                # Inactive candidate ("не ищет работу") -> dropped before scoring.
                if trace:
                    trace.warn("enrich", f"неактивный кандидат (не ищет работу): {url}")
                continue
            activity = extract_activity(full_text)
            salary = item.get("salary") or common.candidate_salary(
                {**item, "about": full_text[:1500]}
            )
            age = item.get("age") or common.candidate_age(
                {**item, "about": full_text[:600]}
            )
            last_active_year = (
                activity[0] if activity else item.get("last_active_year")
            )
            summary = _build_summary(
                item.get("title"),
                age,
                salary,
                extract_experience_block(page),
                full_text,
                activity=_activity_token(activity),
                city=item.get("city") or filters.get("city"),
                status=_status_from_text(full_text),
                skills=item.get("skills") or [],
            )
            item = {
                **item,
                "age": age,
                "salary": salary,
                "last_active_year": last_active_year,
            }
            if summary:
                item = {**item, "about": summary[:MAX_PROFILE_CHARS]}
            _add(item)
            if trace:
                trace.enrich_ok += 1
            continue

        cards = parse_listing_cards(page, url)
        if cards:
            if trace:
                trace.listing_pages += 1
                trace.expanded += len(cards)
            logger.info("Expanded listing page %s into %s candidates.", url, len(cards))
            for card in cards:
                _add(card)
            continue

        # Listing URLs that cannot be expanded are COMPLETELY BANNED
        # (never returned as batch entries - only individual profiles allowed)
        if is_listing_url(url):
            if trace:
                trace.warn(
                    "enrich", f"подборка без карточек, полностью отброшена: {url}"
                )
            continue

        # Not an obvious individual or listing page: fall back to enriched text.
        text = extract_profile_text(page)
        if text:
            item = {**item, "about": text}
        _add(item)
        if trace:
            trace.enrich_ok += 1

    # Final safety net: no inactive ("не ищет работу") candidate ever reaches the
    # LLM, regardless of which branch produced it.
    resolved = [
        c for c in resolved if not _is_inactive(c.get("title"), c.get("about"))
    ]
    # Drop zombie/old resumes (older than freshness window or older than 18 months
    # when an explicit calendar date like careerist 'от 03 Сентября 2024' is present).
    now = datetime.now(timezone.utc)
    current_year = now.year
    before_stale = len(resolved)
    if pvz_mode:
        # PVZ rule: ban activity years <2024 (require 2024-2026), not <2025.
        resolved = [c for c in resolved if not common.is_pvz_stale(c)]
        resolved = [c for c in resolved if _passes_pvz_strict(c, filters)]
    else:
        resolved = _drop_stale(resolved, current_year)
        dated_dropped = []
        for c in resolved:
            full = _normalise_activity_text(
                " ".join(str(c.get(f) or "") for f in ("title", "about", "location", "city_text"))
            )
            if _is_stale_by_date(full, now):
                dated_dropped.append(c)
        if dated_dropped:
            drop_urls = {c.get("resume_url") for c in dated_dropped}
            resolved = [c for c in resolved if c.get("resume_url") not in drop_urls]
    if trace and len(resolved) < before_stale:
        trace.warn(
            "enrich",
            "отфильтрованы неактуальные резюме (нет активности с "
            f"{current_year - STALE_YEAR_LOOKBACK} г. / старше {MAX_RESUME_AGE_DAYS} дней): {before_stale - len(resolved)}",
        )
    # Strict geographic filter: drop candidates from completely different regions
    # (e.g., Чебоксары when searching for Якутск). Keep candidates in the target
    # city or in nearby towns within the same oblast/krai/republic.
    before_geo = len(resolved)
    resolved = [
        c
        for c in resolved
        if str(c.get("resume_url") or "") not in batch_source_urls
        and not is_banned_listing_or_vacancy_url(str(c.get("resume_url") or ""))
        and not is_listing_url(str(c.get("resume_url") or ""))
        and not _is_category_result_text(
            c.get("title"), c.get("name"), c.get("about")
        )
        and _is_geographically_valid(c, filters)
    ]
    if trace and len(resolved) < before_geo:
        trace.warn(
            "enrich",
            f"отфильтрованы кандидаты из других регионов: {before_geo - len(resolved)}",
        )
    ordered = _prioritise_profiles(resolved)
    if pvz_mode:
        ordered = common.dedup_candidates(ordered)
    logger.info(
        "Resolved %s candidates from %s fetched pages (%s individual, %s batch).",
        len(ordered),
        len(targets),
        sum(1 for c in ordered if is_individual_url(str(c.get("resume_url") or ""))),
        sum(1 for c in ordered if not is_individual_url(str(c.get("resume_url") or ""))),
    )
    return ordered[:MAX_INDIVIDUAL_PROFILES]


async def _guarded(
    name: str, parser: ParserCallable, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Run one parser with a strict timeout, never raising."""
    timeout = SOURCE_TIMEOUTS.get(name, PER_SOURCE_TIMEOUT)
    trace = diagnostics.get_trace()
    try:
        return await asyncio.wait_for(parser(filters, limit), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("Source '%s' timed out after %ss.", name, timeout)
        if trace:
            trace.warn("source", f"источник '{name}' превысил таймаут {timeout}s")
        return []
    except Exception as exc:  # noqa: BLE001 - a single source must not break the run
        logger.warning("Source '%s' failed: %s", name, exc)
        if trace:
            trace.error("source", f"источник '{name}' упал: {exc}")
        return []


def _pick_pvz_parser_fn(
    pkg_fn: ParserCallable,
    root_fn: ParserCallable,
    pkg_orig: ParserCallable,
    root_orig: ParserCallable,
) -> ParserCallable:
    """Pick the monkeypatched parser implementation (root or parsers package).

    Root ``aggregator.py`` imports parsers from ``parsers.`` while many callers
    and tests monkeypatch root ``search_api_parser`` / ``hh_parser``. Honouring
    either patched attribute (and defaulting to ``parsers.`` otherwise) keeps
    monkeypatching predictable without changing production behavior.
    """
    if root_fn is not root_orig:
        return root_fn
    if pkg_fn is not pkg_orig:
        return pkg_fn
    return pkg_fn


def _is_pvz_pool_item_ok(item: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Cheap pre-pool PVZ screen (URL, garbage, city, role fit) before dedup cap.

    Full strict screening (budget, age, freshness, filler, level, full-page text)
    still runs after enrichment in ``resolve_profiles`` and in ``llm_service``.
    """
    if not isinstance(item, dict):
        return False
    url = str(item.get("resume_url") or "")
    if not url or is_banned_listing_or_vacancy_url(url) or is_listing_url(url):
        return False
    if _is_category_result_text(
        item.get("title"), item.get("name"), item.get("about")
    ):
        return False
    if common.has_pvz_garbage_markers(item) or _is_inactive(
        item.get("title"), item.get("about")
    ):
        return False
    if not _is_geographically_valid(item, filters):
        return False
    return common.is_pvz_role_eligible(item)


async def _collect_pvz_pool(
    filters: dict[str, Any], limit: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """PVZ-only collection: Serper first, HH-fallback top-up to a 6-8 pool.

    Serper queries run via ``search_api_parser.search_resumes`` (looked up on the
    module so callers/tests can monkeypatch it). Whenever Serper yields fewer
    than ``PVZ_HH_FALLBACK_TRIGGER`` raw resumes (or fewer than 6 survive basic
    dedup/quality screening), ``hh_parser.search_resumes`` runs as ``HH-fallback``
    to top the pool up to ``PVZ_POOL_TARGET`` (6-8) distinct candidates. Non-PVZ
    searches never take this path.
    """
    fetch_limit = max(int(limit or PVZ_POOL_TARGET), PVZ_POOL_TARGET * 2)
    pool_cap = min(max(1, int(limit or PVZ_POOL_TARGET)), PVZ_POOL_TARGET)

    serper_fn = _pick_pvz_parser_fn(
        search_api_parser.search_resumes,
        _root_search_api_parser.search_resumes,
        _PKG_ORIG_SEARCH_RESUMES,
        _ROOT_ORIG_SEARCH_RESUMES,
    )
    hh_fn = _pick_pvz_parser_fn(
        hh_parser.search_resumes,
        _root_hh_parser.search_resumes,
        _PKG_ORIG_HH_RESUMES,
        _ROOT_ORIG_HH_RESUMES,
    )

    serper_batch = await _guarded(
        "search_api", serper_fn, filters, fetch_limit
    )
    serper_raw = len(serper_batch)

    collected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_person_keys: set[tuple] = set()
    sources: list[str] = []
    survived = {"search_api": 0, "hh": 0}

    def _extend(batch: list[dict[str, Any]], source_name: str) -> None:
        for item in batch or []:
            if len(collected) >= pool_cap:
                break
            if not _is_pvz_pool_item_ok(item, filters):
                continue
            url = str(item["resume_url"])
            if url in seen_urls:
                continue
            person_keys = common.candidate_dedup_keys(item)
            if person_keys and (person_keys & seen_person_keys):
                seen_urls.add(url)
                continue
            seen_urls.add(url)
            seen_person_keys.update(person_keys)
            collected.append(item)
            survived[source_name] += 1
            badge = item.get("source")
            if badge and badge not in sources:
                sources.append(badge)

    _extend(serper_batch, "search_api")

    if (
        serper_raw < PVZ_HH_FALLBACK_TRIGGER
        or len(collected) < min(PVZ_HH_FALLBACK_TRIGGER, pool_cap)
    ) and len(collected) < pool_cap:
        hh_batch = await _guarded(
            "hh", hh_fn, filters, fetch_limit
        )
        _extend(hh_batch, "hh")
        logger.info(
            "PVZ HH-fallback ran (Serper raw=%s, pool before top-up < %s).",
            serper_raw,
            PVZ_HH_FALLBACK_TRIGGER,
        )

    trace = diagnostics.get_trace()
    if trace is not None:
        trace.serper_kept = survived["search_api"]
        trace.hh_kept = survived["hh"]

    logger.info(
        "Collected %s PVZ pool resumes from sources: %s | Serper kept=%s/%s, "
        "HH-fallback kept=%s.",
        len(collected),
        sources or "none",
        survived["search_api"],
        serper_raw,
        survived["hh"],
    )
    return collected, sources


async def collect_resumes(
    filters: dict[str, Any], limit: int = MAX_RAW_PROFILES
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch and deduplicate resumes from all sources concurrently.

    Every source still runs concurrently, but the results are merged in
    ``_SOURCES`` priority order: the Serper-backed ``search_api`` resumes (which
    actually matched ``{role} {city}``) are added first and fill the budget
    ahead of the generic ``hh`` fallback. A full HH batch can therefore never
    consume the whole budget and push the Serper resumes out — the exact bug
    that produced ``Collected 25 unique resumes from sources: ['HH.ru']`` right
    after ``Serper parser collected 18 resumes``.

    Returns the deduplicated resume list and the contributing source badges,
    and logs how many Serper vs HH resumes survived deduplication.

    PVZ searches use a dedicated Serper-first + HH-fallback pool (6-8 candidates)
    via ``_collect_pvz_pool``; non-PVZ searches keep the logic below unchanged.
    """
    if common.is_pvz_filters(filters):
        return await _collect_pvz_pool(filters, limit)

    batches = await asyncio.gather(
        *(_guarded(name, parser, filters, limit) for name, parser in _SOURCES),
        return_exceptions=True,
    )

    received: dict[str, int] = {}
    for (name, _parser), batch in zip(_SOURCES, batches):
        if isinstance(batch, BaseException):
            logger.warning("Source '%s' raised: %s", name, batch)
            received[name] = 0
        else:
            received[name] = len(batch)

    collected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_person_keys: set[tuple] = set()
    pvz_mode = common.is_pvz_filters(filters)
    sources: list[str] = []
    survived: dict[str, int] = {}

    for (name, _parser), batch in zip(_SOURCES, batches):
        if isinstance(batch, BaseException):
            survived[name] = 0
            continue
        kept = 0
        for item in batch:
            url = item.get("resume_url")
            if not url or url in seen_urls:
                continue
            if pvz_mode:
                person_keys = common.candidate_dedup_keys(item)
                if person_keys and (person_keys & seen_person_keys):
                    seen_urls.add(url)
                    continue
                seen_person_keys.update(person_keys)
            seen_urls.add(url)
            collected.append(item)
            kept += 1
            badge = item.get("source")
            if badge and badge not in sources:
                sources.append(badge)
            if len(collected) >= limit:
                break
        survived[name] = kept
        if len(collected) >= limit:
            break

    trace = diagnostics.get_trace()
    if trace is not None:
        trace.serper_kept = survived.get("search_api", 0)
        trace.hh_kept = survived.get("hh", 0)

    logger.info(
        "Collected %s unique resumes from sources: %s | Serper kept=%s/%s, "
        "HH kept=%s/%s (survived/received).",
        len(collected),
        sources or "none",
        survived.get("search_api", 0),
        received.get("search_api", 0),
        survived.get("hh", 0),
        received.get("hh", 0),
    )
    return collected, sources


async def aggregate_resumes(filters: dict[str, Any]) -> AggregationResult:
    """Collect resumes and hand them all to the LLM for semantic scoring.

    Runs the full black-box pipeline inside a :class:`diagnostics.DiagnosticTrace`
    so every stage (Serper, listing expansion, HTML enrichment, Groq and delivery)
    records its own warnings/errors: no resume is dropped before scoring, listing
    pages are expanded into individual candidates, and the finished trace is kept
    for the admin report and the /diag command. Returns an AggregationResult
    (with the trace attached) so callers can distinguish "no real resumes found"
    (raw_count == 0) from "found but none matched" (empty candidates).
    """
    trace = diagnostics.DiagnosticTrace(filters=dict(filters))
    token = diagnostics.set_trace(trace)
    try:
        raw_resumes, sources = await collect_resumes(filters)
        trace.raw_count = len(raw_resumes)
        if not raw_resumes:
            trace.error("collect", "ни одна площадка не вернула резюме")
            return AggregationResult(
                candidates=[], raw_count=0, sources=[], trace=trace
            )

        try:
            profiles = await resolve_profiles(raw_resumes, filters)
        except Exception as exc:  # noqa: BLE001 - resolution must never break a search
            logger.warning("Profile resolution failed: %s", exc)
            trace.error("resolve", f"сбой разбора подборок/профилей: {exc}")
            profiles = raw_resumes[:MAX_INDIVIDUAL_PROFILES]
        trace.profile_count = len(profiles)
        if not profiles:
            trace.error("resolve", "после разбора подборок не осталось профилей")

        candidates = await llm_service.score_resumes(filters, profiles)
        trace.candidate_count = len(candidates)
        if not candidates:
            trace.warn("llm", "LLM не вернул ни одного подходящего кандидата")
        return AggregationResult(
            candidates=candidates,
            raw_count=len(raw_resumes),
            relevant_count=len(profiles),
            sources=sources,
            trace=trace,
        )
    finally:
        diagnostics.set_last_trace(trace)
        diagnostics.reset_trace(token)
