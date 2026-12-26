"""Telegram public job-channel parser.

Scrapes the official web preview (``https://t.me/s/{channel}``) which is public,
requires no authentication and is not IP-blocked on cloud servers. Posts are
filtered for candidate resume markers matching the requested city / role.
"""

import logging
from typing import Any

from bs4 import BeautifulSoup

from config import TG_JOB_CHANNELS
from parsers import common

logger = logging.getLogger(__name__)

TME_PREVIEW_URL = "https://t.me/s/{channel}"
SOURCE = "Telegram"

# Phrases that signal a candidate looking for a job (a resume post).
RESUME_MARKERS = (
    "ищу работу",
    "ищу подработку",
    "ищу вакансию",
    "в поиске работы",
    "рассмотрю вакансии",
    "рассматриваю вакансии",
    "резюме",
    "опыт работы",
    "ищу место работы",
    "готова работать",
    "готов работать",
)

# Cap how many channels we hit per search to stay within the time budget.
MAX_CHANNELS = 12


def _matches_filters(text: str, filters: dict[str, Any]) -> bool:
    """Return True when a post looks like a matching candidate resume."""
    lowered = text.lower()

    if not any(marker in lowered for marker in RESUME_MARKERS):
        return False

    city = (filters.get("city") or "").strip().lower()
    city_match = bool(city) and city in lowered

    tokens = common.keyword_tokens(filters)
    role_match = any(token in lowered for token in tokens)

    # When neither a city nor keywords are provided, accept any resume post.
    if not city and not tokens:
        return True
    return city_match or role_match


def search_channels() -> list[str]:
    """Return the channel list to scrape for this search."""
    return TG_JOB_CHANNELS[:MAX_CHANNELS]


async def search_resumes(
    filters: dict[str, Any], limit: int = 25
) -> list[dict[str, Any]]:
    """Scrape public Telegram channels for matching resume posts."""
    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    session = common.new_session()
    try:
        for channel in search_channels():
            if len(results) >= limit:
                break
            try:
                html = await common.fetch_html(
                    session, TME_PREVIEW_URL.format(channel=channel)
                )
            except common.RateLimitedError as exc:
                logger.info("Telegram preview rate limited (%s): %s", channel, exc)
                continue
            except Exception as exc:  # noqa: BLE001 - one channel must not break the run
                logger.info("Telegram channel %s failed: %s", channel, exc)
                continue

            _collect(html, channel, filters, results, seen, limit)
    finally:
        await session.close()

    logger.info("Telegram parser collected %s matching posts.", len(results))
    return results[:limit]


def _collect(
    html: str,
    channel: str,
    filters: dict[str, Any],
    results: list[dict[str, Any]],
    seen: set[str],
    limit: int,
) -> None:
    """Parse a channel preview page and append matching resume posts."""
    soup = BeautifulSoup(html, "lxml")

    for post in soup.select(".tgme_widget_message"):
        data_post = post.get("data-post")  # e.g. "channel/12345"
        if not data_post:
            continue

        text_node = post.select_one(".tgme_widget_message_text")
        text = common.clean_text(text_node.get_text(" ")) if text_node else None
        if not text or not _matches_filters(text, filters):
            continue

        url = f"https://t.me/{data_post}"
        if url in seen:
            continue
        seen.add(url)

        results.append(
            {
                "id": common.make_id(url),
                "name": _extract_name(text),
                "title": _extract_title(text),
                "city": filters.get("city"),
                "salary": _extract_salary(text),
                "experience_years": None,
                "skills": [],
                "about": text[:400],
                "resume_url": url,
                "source": SOURCE,
            }
        )
        if len(results) >= limit:
            break


def _extract_name(text: str) -> str:
    """Best-effort extraction of a candidate name from a post."""
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    for sep in ("—", "–", ":", ","):
        if sep in first_line:
            candidate = common.clean_text(first_line.split(sep, 1)[0])
            if candidate and len(candidate) <= 40:
                return candidate
    return "Кандидат (Telegram)"


def _extract_title(text: str) -> str:
    """Best-effort extraction of a desired role from a post."""
    lowered = text.lower()
    for separator in ("—", "–", ":", ","):
        if separator in text:
            tail = common.clean_text(text.split(separator, 1)[1])
            if tail:
                return tail[:80]
    # Fall back to the first sentence.
    sentence = common.clean_text(lowered.split(".")[0])
    return sentence[:80] if sentence else "Резюме"


def _extract_salary(text: str) -> int | None:
    """Best-effort extraction of a salary expectation from a post."""
    lowered = text.lower()
    for marker in ("зарплат", "оклад", "зп", "₽", "руб", "тыс"):
        if marker in lowered:
            return common.to_int(text)
    return None
