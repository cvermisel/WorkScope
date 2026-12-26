"""Telegram public job-channel parser.

Scrapes the official web preview (``https://t.me/s/{channel}``) which is public,
requires no authentication and is not IP-blocked on cloud servers. Posts are
filtered for candidate resume markers matching the requested city / role.
"""

import logging
import re
from typing import Any

from bs4 import BeautifulSoup

from config import TG_JOB_CHANNELS
from parsers import common

logger = logging.getLogger(__name__)

TME_PREVIEW_URL = "https://t.me/s/{channel}"
SOURCE = "Telegram"

# Phrases that signal a candidate looking for a job (a resume post). Only these
# are kept — employer ads are thrown away below.
RESUME_MARKERS = (
    "ищу работу",
    "ищу подработку",
    "ищу вакансию",
    "ищу место работы",
    "в поиске работы",
    "рассмотрю вакансии",
    "рассмотрю предложения",
    "рассматриваю вакансии",
    "рассматриваю предложения",
    "резюме",
    "опыт работы",
    "обо мне",
    "готова работать",
    "готов работать",
)

# Phrases that signal an employer hiring staff (an ad, not a candidate). Any post
# containing one of these is rejected even if it also has a resume marker.
EMPLOYER_MARKERS = (
    "требуется",
    "требуются",
    "ищем",
    "ищу модератора",
    "ищу сотрудника",
    "ищу специалиста",
    "ищу работника",
    "ищу повара",
    "ищу официанта",
    "ищу продавца",
    "ищу бариста",
    "ищу администратора",
    "в поиске су-шефа",
    "в поиске бариста",
    "в поиске повара",
    "в поиске официанта",
    "в поиске продавца",
    "в поиске администратора",
    "мы предлагаем",
    "оклад",
    "график работы",
    "обязанности",
    "приглашаем",
)

# Known Russian cities mapped to inflection-tolerant aliases (matched at a word
# start). Used to strictly exclude posts from a city other than the requested one.
_KNOWN_CITY_ALIASES: dict[str, tuple[str, ...]] = {
    "москва": ("москв",),
    "санкт-петербург": ("санкт-петербург", "петербург", "спб", "питер"),
    "новосибирск": ("новосибирск",),
    "екатеринбург": ("екатеринбург",),
    "казань": ("казан",),
    "нижний новгород": ("нижний новгород",),
    "челябинск": ("челябинск",),
    "самара": ("самар",),
    "омск": ("омск",),
    "ростов-на-дону": ("ростов-на-дону", "ростов"),
    "уфа": ("уфа", "уфе", "уфы"),
    "красноярск": ("красноярск",),
    "воронеж": ("воронеж",),
    "пермь": ("перми", "пермь", "пермский"),
    "волгоград": ("волгоград",),
    "краснодар": ("краснодар",),
    "саратов": ("саратов",),
    "тюмень": ("тюмен",),
    "иркутск": ("иркутск",),
    "хабаровск": ("хабаровск",),
    "владивосток": ("владивосток",),
    "ярославль": ("ярославл",),
    "томск": ("томск",),
    "кемерово": ("кемеров",),
    "рязань": ("рязан",),
    "астрахань": ("астрахан",),
    "пенза": ("пенз",),
    "липецк": ("липецк",),
    "киров": ("киров",),
    "тула": ("тула", "туле", "тулы"),
    "калининград": ("калининград",),
    "курск": ("курск",),
    "сочи": ("сочи",),
    "ставрополь": ("ставропол",),
    "улан-удэ": ("улан-удэ",),
    "тверь": ("тверь", "твери"),
    "брянск": ("брянск",),
    "белгород": ("белгород",),
    "сургут": ("сургут",),
    "архангельск": ("архангельск",),
    "калуга": ("калуг",),
    "смоленск": ("смоленск",),
    "курган": ("курган",),
    "мурманск": ("мурманск",),
    "тамбов": ("тамбов",),
    "петрозаводск": ("петрозаводск",),
    "кострома": ("костром",),
    "севастополь": ("севастопол",),
    "симферополь": ("симферопол",),
    "якутск": ("якутск",),
    "махачкала": ("махачкал",),
    "иваново": ("иваново",),
    "тольятти": ("тольятти",),
    "барнаул": ("барнаул",),
    "ульяновск": ("ульяновск",),
    "ижевск": ("ижевск",),
    "чебоксары": ("чебоксар",),
    "череповец": ("череповец",),
    "подольск": ("подольск",),
    "чита": ("чита", "чите", "читу"),
    "новокузнецк": ("новокузнецк",),
    "магнитогорск": ("магнитогорск",),
}

# Cap how many channels we hit per search to stay within the time budget.
MAX_CHANNELS = 12


def _text_mentions(text: str, aliases: tuple[str, ...]) -> bool:
    """Return True when any alias appears at a word start in ``text``."""
    return any(re.search(r"\b" + re.escape(alias), text) for alias in aliases)


def _city_aliases_for(city: str) -> tuple[str, ...]:
    """Resolve a city name to a set of inflection-tolerant match aliases."""
    normalized = city.strip().lower().replace("ё", "е")
    if not normalized:
        return ()
    for canonical, aliases in _KNOWN_CITY_ALIASES.items():
        canonical_norm = canonical.replace("ё", "е")
        if canonical_norm == normalized or any(
            normalized.startswith(alias) or alias.startswith(normalized)
            for alias in aliases
        ):
            return aliases
    # Unknown city: derive a root that still tolerates Russian case endings.
    return (normalized if len(normalized) <= 4 else normalized[:-1],)


def _matches_filters(text: str, filters: dict[str, Any]) -> bool:
    """Return True when a post is a job-seeker resume for the requested city/role."""
    lowered = text.lower().replace("ё", "е")

    # 1. Reject employer ads — they hire staff, they are not candidates.
    if any(marker in lowered for marker in EMPLOYER_MARKERS):
        return False

    # 2. Keep only genuine job-seeker resumes.
    if not any(marker in lowered for marker in RESUME_MARKERS):
        return False

    city = (filters.get("city") or "").strip()
    tokens = common.keyword_tokens(filters)
    role_match = any(token in lowered for token in tokens) if tokens else False

    if city:
        target_aliases = _city_aliases_for(city)
        # The requested city is present -> the candidate belongs here.
        if _text_mentions(lowered, target_aliases):
            return True
        # A different known city is present -> strictly exclude (wrong city).
        for aliases in _KNOWN_CITY_ALIASES.values():
            if aliases == target_aliases:
                continue
            if _text_mentions(lowered, aliases):
                return False
        # No city stated at all -> accept only when the role matches.
        return role_match

    # No city requested: accept when the role matches (or nothing to match on).
    if tokens:
        return role_match
    return True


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
