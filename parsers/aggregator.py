"""Aggregator.

Runs every source parser concurrently, enforces a strict per-source timeout,
deduplicates candidates by URL and finally hands up to 25 real candidate
profiles to the LLM for scoring and ranking.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import llm_service
from config import MAX_RAW_RESUMES
from parsers import (
    avito_parser,
    hh_parser,
    rabota_parser,
    search_api_parser,
    tg_jobs_parser,
    web_fallback,
)

logger = logging.getLogger(__name__)

# Default per-source wall-clock cap. Generous enough to absorb one request retry.
PER_SOURCE_TIMEOUT = 20
# Sources whose work is only a fast fallback: fail quickly so the user is not
# left waiting on slow search engines. Everything runs concurrently, so the
# slowest source dominates the total wait — capping these two at 6s keeps the
# whole search around 4-6 seconds instead of ~22s.
SOURCE_TIMEOUTS: dict[str, int] = {
    "search_api": 6,
    "web": 6,
}
# Maximum number of unique real resumes forwarded to the LLM.
MAX_RAW_PROFILES = MAX_RAW_RESUMES

ParserCallable = Callable[[dict[str, Any], int], Awaitable[list[dict[str, Any]]]]

# Every source runs concurrently; order only affects logging.
_SOURCES: list[tuple[str, ParserCallable]] = [
    ("hh", hh_parser.search_resumes),
    ("avito", avito_parser.search_resumes),
    ("rabota", rabota_parser.search_resumes),
    ("search_api", search_api_parser.search_resumes),
    ("telegram", tg_jobs_parser.search_resumes),
    ("web", web_fallback.search_resumes),
]


@dataclass
class AggregationResult:
    """Outcome of a multi-source search.

    Attributes:
        candidates: scored, ranked candidates ready for the UI (<= 5).
        raw_count: number of unique real resumes collected across sources.
        relevant_count: number of resumes that passed the strict role filter.
        sources: source badges that returned at least one resume.
    """

    candidates: list[dict[str, Any]] = field(default_factory=list)
    raw_count: int = 0
    relevant_count: int = 0
    sources: list[str] = field(default_factory=list)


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

    Returns the deduplicated resume list and the list of contributing sources.
    """
    batches = await asyncio.gather(
        *(_guarded(name, parser, filters, limit) for name, parser in _SOURCES),
        return_exceptions=True,
    )

    collected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    sources: list[str] = []

    for batch in batches:
        if isinstance(batch, BaseException):
            logger.warning("Unexpected parser exception: %s", batch)
            continue
        for item in batch:
            url = item.get("resume_url")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            collected.append(item)
            badge = item.get("source")
            if badge and badge not in sources:
                sources.append(badge)
            if len(collected) >= limit:
                break

    logger.info(
        "Collected %s unique resumes from sources: %s", len(collected), sources or "none"
    )
    return collected, sources


async def aggregate_resumes(filters: dict[str, Any]) -> AggregationResult:
    """Collect resumes, drop unrelated professions, then score/rank the rest.

    Returns an AggregationResult so callers can distinguish "no real resumes
    found" (raw_count == 0) from "found but none relevant" (relevant_count == 0)
    and "found but none matched" (empty candidates).
    """
    raw_resumes, sources = await collect_resumes(filters)
    if not raw_resumes:
        return AggregationResult(candidates=[], raw_count=0, sources=[])

    # Strict role relevance: discard candidates whose title/summary has zero
    # overlap with the target role before spending any LLM call on them.
    relevant = llm_service.filter_relevant(filters, raw_resumes)
    if not relevant:
        logger.info(
            "No role-relevant candidates among %s resumes; skipping scoring.",
            len(raw_resumes),
        )
        return AggregationResult(
            candidates=[],
            raw_count=len(raw_resumes),
            relevant_count=0,
            sources=sources,
        )

    candidates = await llm_service.score_resumes(filters, relevant)
    return AggregationResult(
        candidates=candidates,
        raw_count=len(raw_resumes),
        relevant_count=len(relevant),
        sources=sources,
    )
