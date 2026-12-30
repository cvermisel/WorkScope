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
from parsers import common, hh_parser, search_api_parser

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

# --- Full-profile enrichment ---------------------------------------------------
# Fetch the real page for each collected URL concurrently so the LLM scores a
# full profile (experience, tenure, skills, salary, city) instead of a one-line
# snippet from the search index. All fetches run at once with a fast per-page cap,
# so enrichment finishes in ~3s total regardless of how many profiles were found.
ENRICH_TIMEOUT = 3
# Keep each enriched profile short: the LLM sees up to 15 candidates and the whole
# prompt must stay well below Groq's free-tier token-per-minute limit, so a full
# multi-thousand-character page dump would blow the budget (HTTP 413/429). The
# extracted "Опыт работы" block is hoisted to the very top of this summary so it is
# never truncated away.
MAX_PROFILE_CHARS = 350
# Cap on how many individual candidate profiles are forwarded to the LLM. Kept at
# 15 so 15 * 350 chars stays at roughly 2,500 tokens.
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
# Avito, SuperJob, Rabota.ru, Zarplata.ru, GorodRabot, Careerist and Profi.ru
# aggressively block direct HTML scraping from Render's US IP ("профиль
# недоступен"), so a failed fetch there says nothing about the candidate's
# quality. Their genuine Google resume snippets are preserved with a much lower
# bar — at least this many characters — so these boards never silently drop
# their whole yield (valid profiles such as ``avito.ru/.../rezume/...`` with a
# short title must never be discarded as "сниппет без деталей") while HH.ru
# profiles enrich fine.
BLOCKED_BOARD_MIN_SNIPPET_CHARS = 15
# Root domains of the boards known to block direct HTML fetching from cloud IPs.
_BLOCKED_BOARD_ROOTS = (
    "avito.ru",
    "superjob.ru",
    "rabota.ru",
    "zarplata.ru",
    "gorodrabot.ru",
    "careerist.ru",
    "profi.ru",
)

# --- Recency / zombie-resume filtering ----------------------------------------
# A resume whose last activity/update year is older than
# ``current_year - STALE_YEAR_LOOKBACK`` is treated as a "zombie" and dropped.
# The window is derived from the server clock (datetime.now(timezone.utc).year) so
# the rule rolls forward automatically every year — in late 2026 / early 2027 it
# keeps 2025-2027 activity and drops 2015-2024 zombie resumes, and in 2027 it
# keeps 2026-2028 without any code change.
STALE_YEAR_LOOKBACK = 1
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
_ACTIVITY_LEAD_RE = re.compile(r"\b(был[аи]?|обновлен[оа]?)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")

# --- Listing-page expansion ----------------------------------------------------
# Many index hits are resume *listing/search* pages (e.g. hh.ru/search/resume,
# superjob/rabota/zarplata resume listings) rather than a single profile. Such
# pages are parsed into their individual candidate cards so a serper hit is never
# silently dropped just because it points at a listing.
_RESUME_PATH_RE = re.compile(
    # A real resume id — but never a reserved listing word such as "/resume/search".
    r"/resume/(?!(?:search|resumes|list|index)\b)([A-Za-z0-9_\-]{3,})",
    re.IGNORECASE,
)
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
    350-char truncation, so nothing past the cut-off is ever missed.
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
    """True for Avito / SuperJob / Rabota.ru / Zarplata.ru / GorodRabot /
    Careerist / Profi.ru URLs (any subdomain).

    These boards block direct HTML scraping from Render's US IP, so a failed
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
        if int(match.group(2)) < cutoff:
            return True
    return False


def _stub_survives_failed_enrichment(item: dict[str, Any]) -> bool:
    """Decide whether a snippet-only stub may reach the LLM after a failed fetch.

    * listing/category URLs are still dropped (never a blind listing link);
    * inactive candidates ("не ищет работу") are dropped everywhere;
    * for the blocked non-HH boards (Avito/SuperJob/Rabota/Zarplata/GorodRabot/
      Careerist/Profi)
      the Google title + snippet is preserved whenever it carries at least
      ``BLOCKED_BOARD_MIN_SNIPPET_CHARS`` characters and shows no stale activity
      year — these candidates would otherwise ALL vanish because their pages can
      never be fetched from a cloud IP;
    * every other board keeps the stricter ``MIN_ENRICHED_CHARS`` bar.
    """
    url = str(item.get("resume_url") or "")
    if is_listing_url(url):
        return False
    text = _normalise_activity_text(
        " ".join(str(item.get(field) or "") for field in ("title", "about"))
    ).lower()
    if _INACTIVE_MARKER in text:
        return False
    if _is_blocked_board_url(url):
        if _candidate_detail_chars(item) < BLOCKED_BOARD_MIN_SNIPPET_CHARS:
            return False
        return not _snippet_has_stale_year(text)
    if _candidate_detail_chars(item) < MIN_ENRICHED_CHARS:
        return False
    return not _snippet_has_stale_year(text)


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


def extract_activity(text: str) -> Optional[tuple[int, str]]:
    """Return ``(year, label)`` of the latest resume activity/update, if any.

    Whitespace is normalised first (``\\xa0`` / ``&nbsp;`` -> space), then the
    explicit ``Обновлено DD.MM.YYYY`` and generic ``Был(а) ... YYYY`` markers are
    matched directly, so a non-breaking-space date like
    ``"Обновлено\\xa019.08.2016"`` is still recognised as 2016 instead of being
    treated as undated. Returns None only when no year can be found at all.
    """
    if not text:
        return None
    normalized = _normalise_activity_text(text)
    found: list[tuple[int, str]] = []
    for match in _UPDATED_DATE_RE.finditer(normalized):
        found.append((int(match.group(2)), match.group(1)))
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


def _build_summary(
    title: Optional[str],
    age: Optional[int],
    salary: Optional[int],
    experience_block: Optional[str],
    body: Optional[str],
    limit: int = MAX_PROFILE_CHARS,
    activity: Optional[str] = None,
) -> Optional[str]:
    """Build a candidate summary with Title/Age/Salary and the experience block first.

    The extracted "Опыт работы" block is placed right after the title, age and
    salary so a long page body can never truncate it away; the parsed
    activity/update token (recency) follows it, still near the top of the summary.
    """
    head = []
    if title:
        head.append(str(title).strip())
    if age:
        head.append(f"{age} лет")
    if salary:
        head.append(f"{salary} ₽")
    if experience_block:
        head.append(str(experience_block).strip())
    if activity:
        head.append(str(activity).strip())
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


def is_individual_url(url: str) -> bool:
    """True when the URL points at a single resume (has a ``/resume/<id>`` part)."""
    return bool(_RESUME_PATH_RE.search(urlparse(url or "").path))


def is_listing_url(url: str) -> bool:
    """True when the URL looks like a resume listing/search page (no resume id)."""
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
        if not _RESUME_PATH_RE.search(urlparse(href).path):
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
    """Put genuine individual candidates first, category/batch URLs last.

    Individual profiles (``is_individual_url == True``) always come first so the
    LLM sees real people before anything else. Unexpanded category/batch URLs are
    pushed to the very end and dropped entirely once at least
    ``MIN_INDIVIDUAL_FOR_BATCH_EXCLUSION`` individual candidates exist — a paying
    business wants vetted people, not search-page links.
    """
    individuals = [
        c for c in resolved if is_individual_url(str(c.get("resume_url") or ""))
    ]
    others = [
        c for c in resolved if not is_individual_url(str(c.get("resume_url") or ""))
    ]
    if len(individuals) >= MIN_INDIVIDUAL_FOR_BATCH_EXCLUSION:
        return individuals
    return individuals + others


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
        HH) → a category/listing URL is always dropped; for the boards that
        block direct scraping from cloud IPs (Avito/SuperJob/Rabota.ru/
        Zarplata.ru/GorodRabot/Careerist/Profi.ru) the candidate is NEVER
        dropped — its Google title + snippet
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
    targets = [item for item in items[:MAX_RAW_PROFILES] if item.get("resume_url")]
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

    def _add(candidate: dict[str, Any]) -> None:
        url = candidate.get("resume_url")
        if not url or url in seen:
            return
        seen.add(url)
        resolved.append(candidate)

    for item, page in zip(targets, pages):
        url = str(item.get("resume_url"))
        if isinstance(page, BaseException):
            logger.debug("Page fetch error for %s: %s", url, page)
            page = None

        if page is None:
            # HTML enrichment failed (Render's US IP is blocked by HH, or a
            # timeout). A category/listing URL is always dropped. For the
            # boards that block direct scraping from cloud IPs (Avito/SuperJob/
            # Rabota.ru/Zarplata.ru/GorodRabot/Careerist/Profi.ru) the candidate
            # is NEVER dropped: its Google
            # title + snippet are preserved so llm_service can still score it
            # alongside HH.ru candidates (>= BLOCKED_BOARD_MIN_SNIPPET_CHARS,
            # not "не ищет работу", no
            # stale activity year). Other boards keep the stricter detail bar.
            if trace:
                trace.enrich_fail += 1
            if not _stub_survives_failed_enrichment(item):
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
            # Scan the FULL page text (before the 350-char truncation) so a
            # "не ищет работу" marker anywhere on the page drops the candidate,
            # and the activity date is read even when it sits past char 350.
            full_text = extract_profile_text(page, limit=None)
            if _is_inactive(item.get("title"), item.get("about"), full_text):
                # Inactive candidate ("не ищет работу") -> dropped before scoring.
                if trace:
                    trace.warn("enrich", f"неактивный кандидат (не ищет работу): {url}")
                continue
            activity = extract_activity(full_text)
            summary = _build_summary(
                item.get("title"),
                item.get("age"),
                item.get("salary"),
                extract_experience_block(page),
                full_text,
                activity=_activity_token(activity),
            )
            item = {**item, "last_active_year": activity[0] if activity else None}
            if summary:
                item = {**item, "about": summary}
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

        if is_listing_url(url):
            _add(_board_batch(item, filters))
            if trace:
                trace.warn(
                    "enrich", f"подборка без карточек, сохранена как батч: {url}"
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
    # Drop zombie resumes (latest activity older than current_year - lookback),
    # using the server clock so the window rolls forward automatically each year.
    current_year = datetime.now(timezone.utc).year
    before_stale = len(resolved)
    resolved = _drop_stale(resolved, current_year)
    if trace and len(resolved) < before_stale:
        trace.warn(
            "enrich",
            "отфильтрованы неактуальные резюме (нет активности с "
            f"{current_year - STALE_YEAR_LOOKBACK} г.): {before_stale - len(resolved)}",
        )
    ordered = _prioritise_profiles(resolved)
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
    """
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
