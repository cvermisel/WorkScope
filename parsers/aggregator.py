"""Aggregator.

Runs every source parser concurrently, enforces a strict per-source timeout,
deduplicates candidates by URL, enriches the top profiles with their full page
text and finally hands every fetched candidate profile (up to MAX_RAW_RESUMES)
to the LLM for semantic scoring and ranking.
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import aiohttp
from bs4 import BeautifulSoup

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
# Fetch the real page for the top N candidates concurrently so the LLM scores a
# full profile (experience, tenure, skills, salary, city) instead of a one-line
# snippet from the search index. All fetches run at once with a fast per-page cap,
# so enrichment finishes in ~3s total regardless of N.
ENRICH_TOP_N = 10
ENRICH_TIMEOUT = 3
# Keep each enriched profile short: the LLM sees up to 12 candidates and the whole
# prompt must stay well below Groq's free-tier token-per-minute limit, so a full
# multi-thousand-character page dump would blow the budget (HTTP 413/429).
MAX_PROFILE_CHARS = 350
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
        candidates: scored, ranked candidates ready for the UI (3-7).
        raw_count: number of unique real resumes collected across sources.
        relevant_count: number of resumes forwarded to the LLM for scoring.
        sources: source badges that returned at least one resume.
    """

    candidates: list[dict[str, Any]] = field(default_factory=list)
    raw_count: int = 0
    relevant_count: int = 0
    sources: list[str] = field(default_factory=list)


def extract_profile_text(html: str, limit: int = MAX_PROFILE_CHARS) -> str:
    """Extract clean, readable text from a resume page (bounded length)."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_STRIP_TAGS):
        tag.decompose()
    text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
    return text[:limit]


async def _fetch_profile_text(
    session: aiohttp.ClientSession, url: str
) -> Optional[str]:
    """Fetch one resume page and return its clean text (3s cap, browser UA)."""
    try:
        async with session.get(
            url, timeout=aiohttp.ClientTimeout(total=ENRICH_TIMEOUT)
        ) as resp:
            if resp.status != 200:
                return None
            html = await resp.text(errors="ignore")
    except Exception as exc:  # noqa: BLE001 - enrichment is best-effort
        logger.debug("Profile fetch failed for %s: %s", url, exc)
        return None
    return extract_profile_text(html) or None


async def enrich_profiles(profiles: list[dict[str, Any]]) -> None:
    """Replace short snippets with full page text for the top ENRICH_TOP_N profiles.

    Enrichment is best-effort: any failure leaves the original snippet untouched
    so the search still returns candidates.
    """
    targets = [p for p in profiles[:ENRICH_TOP_N] if p.get("resume_url")]
    if not targets:
        return

    session = common.new_session()
    try:
        texts = await asyncio.gather(
            *(_fetch_profile_text(session, str(p["resume_url"])) for p in targets),
            return_exceptions=True,
        )
    finally:
        await session.close()

    enriched = 0
    for profile, text in zip(targets, texts):
        if isinstance(text, str) and text:
            profile["about"] = text
            enriched += 1
    logger.info("Enriched %s/%s top profiles with full text.", enriched, len(targets))


async def _guarded(
    name: str, parser: ParserCallable, filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Run one parser with a strict timeout, never raising."""
    timeout = SOURCE_TIMEOUTS.get(name, PER_SOURCE_TIMEOUT)
    try:
        return await asyncio.wait_for(parser(filters, limit), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("Source '%s' timed out after %ss.", name, timeout)
        return []
    except Exception as exc:  # noqa: BLE001 - a single source must not break the run
        logger.warning("Source '%s' failed: %s", name, exc)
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

    No resume is dropped before scoring: every fetched profile (up to
    MAX_RAW_PROFILES) goes to ``score_resumes`` so the AI judges relevance
    semantically rather than via a brittle substring match. Returns an
    AggregationResult so callers can distinguish "no real resumes found"
    (raw_count == 0) from "found but none matched" (empty candidates).
    """
    raw_resumes, sources = await collect_resumes(filters)
    if not raw_resumes:
        return AggregationResult(candidates=[], raw_count=0, sources=[])

    profiles = raw_resumes[:MAX_RAW_PROFILES]
    try:
        await enrich_profiles(profiles)
    except Exception as exc:  # noqa: BLE001 - enrichment must never break a search
        logger.warning("Profile enrichment failed: %s", exc)
    candidates = await llm_service.score_resumes(filters, profiles)
    return AggregationResult(
        candidates=candidates,
        raw_count=len(raw_resumes),
        relevant_count=len(profiles),
        sources=sources,
    )
