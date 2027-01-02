"""Shared helpers for the parsers package.

Centralizes HTTP fetching (with retries + strict timeouts), text normalization,
id generation, source/badge mapping and search-phrase/keyword helpers so every
individual parser stays small and consistent.
"""

import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

import aiohttp

from parsers import cities

logger = logging.getLogger(__name__)

# Strict per-request timeout (seconds) and automatic retry policy.
REQUEST_TIMEOUT = 10
MAX_ATTEMPTS = 2
BACKOFF_BASE = 0.6

# Realistic desktop Chrome headers so job boards treat us as a normal browser.
DESKTOP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}


class RateLimitedError(RuntimeError):
    """Raised when a source prompts a hard block (403) or an exhausted 429."""


class RetryableError(RuntimeError):
    """Raised for transient failures (429/5xx) that may succeed on retry."""


def new_session() -> aiohttp.ClientSession:
    """Create an aiohttp session pre-configured with browser headers."""
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
        headers=DESKTOP_HEADERS,
    )


def _merge_headers(headers: Optional[dict[str, str]]) -> dict[str, str]:
    merged = dict(DESKTOP_HEADERS)
    if headers:
        merged.update(headers)
    return merged


async def _request(
    session: aiohttp.ClientSession,
    url: str,
    *,
    method: str = "GET",
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    json_data: Any = None,
) -> tuple[aiohttp.ClientResponse, str]:
    """Perform a request with retries and strict timeouts.

    Retries transient failures (429/5xx and network errors) up to MAX_ATTEMPTS
    with exponential backoff. Raises RateLimitedError on 403 / exhausted 429 and
    RuntimeError on other 4xx responses.
    """
    merged = _merge_headers(headers)
    last_exc: Optional[Exception] = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            async with session.request(
                method, url, params=params, headers=merged, json=json_data
            ) as resp:
                if resp.status == 403:
                    raise RateLimitedError(f"{url} -> HTTP 403")
                if resp.status == 429:
                    raise RetryableError(f"{url} -> HTTP 429")
                if resp.status >= 500:
                    raise RetryableError(f"{url} -> HTTP {resp.status}")
                if resp.status >= 400:
                    raise RuntimeError(f"{url} -> HTTP {resp.status}")
                # Fully read the body inside the retry loop.
                body = await resp.text()
                return resp, body
        except RateLimitedError:
            raise
        except (RetryableError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt < MAX_ATTEMPTS:
                await asyncio.sleep(BACKOFF_BASE * (2 ** (attempt - 1)))
                continue
            if isinstance(exc, RetryableError) and "429" in str(exc):
                raise RateLimitedError(str(exc)) from exc
            raise

    raise last_exc or RuntimeError("Request failed without an exception.")


async def fetch_html(
    session: aiohttp.ClientSession,
    url: str,
    *,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> str:
    """Fetch a page and return its HTML text (retrying transient failures)."""
    _resp, body = await _request(session, url, params=params, headers=headers)
    return body


async def fetch_json(
    session: aiohttp.ClientSession,
    url: str,
    *,
    method: str = "GET",
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    json_data: Any = None,
) -> Any:
    """Fetch a JSON document (retrying transient failures)."""
    _resp, body = await _request(
        session, url, method=method, params=params, headers=headers, json_data=json_data
    )
    try:
        return json.loads(body)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc


def make_id(url: str) -> str:
    """Build a stable, collision-resistant id from a URL."""
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:16]


def clean_text(value: Any) -> Optional[str]:
    """Collapse whitespace and return None for empty values."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def to_int(value: Any) -> Optional[int]:
    """Extract an integer (e.g. a salary) from arbitrary text, else None."""
    if value is None:
        return None
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else None


def split_name_and_title(text: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Split a combined 'Иван Иванов, Python-разработчик' string."""
    cleaned = clean_text(text)
    if not cleaned:
        return None, None
    if "," in cleaned:
        name, title = cleaned.split(",", 1)
        return clean_text(name), clean_text(title)
    return cleaned, None


def source_badge(url: str) -> str:
    """Return the Russian source badge for a resume URL."""
    lowered = url.lower()
    if "t.me/" in lowered or "telegram" in lowered:
        return "Telegram"
    if "hh.ru" in lowered:
        return "HH.ru"
    if "avito.ru" in lowered:
        return "Авито"
    if "rabota.ru" in lowered:
        return "Работа.ру"
    if "superjob.ru" in lowered:
        return "SuperJob"
    if "zarplata.ru" in lowered:
        return "Зарплата.ру"
    return "Веб"


def search_phrases(filters: dict[str, Any], limit: int = 3) -> list[str]:
    """Return 1..limit deduplicated search phrases for a set of filters.

    Prefers LLM-generated synonyms (`keywords_list`), then falls back to the
    raw keywords, then to must-have requirements. Only for PVZ roles returns
    clean space-separated plain phrases (no OR/parentheses/quotes).
    """
    if is_pvz_filters(filters):
        return pvz_search_phrases(filters, limit=limit)
    phrases: list[str] = []
    for phrase in filters.get("keywords_list") or []:
        cleaned = clean_text(phrase)
        if cleaned:
            phrases.append(cleaned)

    if not phrases:
        joined = " ".join(str(k) for k in (filters.get("keywords") or [])).strip()
        if joined:
            phrases.append(joined)
        else:
            must = " ".join(str(m) for m in (filters.get("must_have") or [])).strip()
            if must:
                phrases.append(must)

    # Deduplicate while preserving order.
    unique: list[str] = []
    for phrase in phrases:
        if phrase not in unique:
            unique.append(phrase)
    return unique[:limit]


def keyword_tokens(filters: dict[str, Any]) -> list[str]:
    """Return lowercase keyword tokens (>= 3 chars) used to match free text."""
    tokens: set[str] = set()
    for phrase in filters.get("keywords_list") or []:
        tokens.update(str(phrase).lower().split())
    for keyword in filters.get("keywords") or []:
        tokens.update(str(keyword).lower().split())
    return [t for t in tokens if len(t) >= 3]


# --- Pickup-point (ПВЗ) roles: detection, query expansion & snippet matching ----
# Everything in this section applies ONLY when is_pvz_role / is_pvz_filters is True.
# Non-PVZ roles never enter these branches and keep their exact prior behavior.

PVZ_SYNONYMS: tuple[str, ...] = (
    "ПВЗ",
    "пункт выдачи",
    "Wildberries",
    "Ozon",
    "оператор выдачи",
    "менеджер по работе с клиентами",
)

# Clean short phrases (no OR / parentheses / quotes) for broad PVZ, retail and
# warehouse recall in regional cities.
PVZ_PLAIN_PHRASES: tuple[str, ...] = (
    "менеджер ПВЗ",
    "оператор ПВЗ",
    "пункт выдачи",
    "продавец-кассир",
    "кладовщик",
)

# Maximum per-candidate profile/summary text length sent to the LLM.
MAX_RESUME_TEXT_CHARS = 1400

# Job titles that commonly hide real PVZ experience (relaxed matching examples).
PVZ_RELAXED_TITLES: tuple[str, ...] = (
    "Продавец-кассир",
    "Администратор",
    "Менеджер по работе с клиентами",
)

# Case-insensitive role markers for pickup-point / marketplace delivery roles.
_PVZ_ROLE_RE = re.compile(
    r"(?:\bпвз|пункт\w*\s+выдач\w*|выдач\w*\s+заказ\w*|\bоператор\s+выдачи\b|"
    r"wildberries|\bwb\b|вайлдбер\w*|\bвб\b|\bozon\b|\bозон\b|"
    r"яндекс[\s.\-]*маркет|yandex[\s.\-]*market)",
    re.IGNORECASE,
)

# Markers proving a snippet/body (not only a title) belongs to a PVZ profile.
_PVZ_MENTION_RE = re.compile(
    r"(?:\bпвз|пункт\w*\s+выдач\w*|выдач\w*\s+заказ\w*|\bоператор\s+выдачи\b|"
    r"wildberries|\bwb\b|\bвб\b|вайлдбер\w*|\bozon\b|\bозон\b|"
    r"яндекс[\s.\-]*маркет|yandex[\s.\-]*market)",
    re.IGNORECASE,
)


def is_pvz_role(role: Any) -> bool:
    """Case-insensitive check for ПВЗ / WB / Wildberries / Ozon / Яндекс Маркет roles.

    Accepts a role string (or an iterable of keywords, or a filters dict).
    Non-PVZ roles such as "Автослесарь" or "Бариста" return False.
    """
    if role is None:
        return False
    if isinstance(role, dict):
        parts: list[Any] = [role.get("role"), role.get("title")]
        parts.extend(role.get("keywords") or [])
        parts.extend(role.get("keywords_list") or [])
        text = " ".join(str(p) for p in parts if p)
    elif isinstance(role, (list, tuple, set)):
        text = " ".join(str(p) for p in role if p)
    else:
        text = str(role)
    return bool(_PVZ_ROLE_RE.search(text))


def is_pvz_filters(filters: Optional[dict[str, Any]]) -> bool:
    """True when search filters target a PVZ role (checks role/keywords fields)."""
    if not isinstance(filters, dict):
        return False
    if filters.get("role") and is_pvz_role(filters["role"]):
        return True
    keywords = list(filters.get("keywords") or []) + list(
        filters.get("keywords_list") or []
    )
    return is_pvz_role(keywords)


def has_pvz_mention(text: Any) -> bool:
    """True when text (title, snippet or resume body) mentions a PVZ keyword."""
    if text is None:
        return False
    return bool(_PVZ_MENTION_RE.search(str(text)))


def is_pvz_profile_match(title: Any, body: Any) -> bool:
    """Relaxed PVZ matching: PVZ evidence accepted in title OR snippet/body.

    A resume titled "Продавец-кассир", "Администратор" or
    "Менеджер по работе с клиентами" therefore matches whenever its snippet/body
    mentions ПВЗ, пункт выдачи, Wildberries, Ozon, Яндекс Маркет, etc.
    """
    return has_pvz_mention(f"{title or ''} {body or ''}")


def pvz_query_role(role: Any = "") -> str:
    """Return a clean plain PVZ phrase (never boolean OR, quotes or parentheses)."""
    text = re.sub(r'[()"“”]', " ", str(role or ""))
    text = re.sub(r"\bOR\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text or PVZ_PLAIN_PHRASES[0]


def pvz_search_phrases(filters: dict[str, Any], limit: int = 4) -> list[str]:
    """Clean short phrases for direct HH search on PVZ roles.

    Returns up to ``limit`` phrases from ``PVZ_PLAIN_PHRASES``.
    Non-PVZ roles never call this function.
    """
    return list(PVZ_PLAIN_PHRASES[: max(1, int(limit or len(PVZ_PLAIN_PHRASES)))])


# --- Shared PVZ filtering & cross-site deduplication helpers --------------------

_PVZ_RELOC_RE = re.compile(
    r"(готов[а]?\s+к\s+переезду|переезд\w*|переехать|переезж\w*|релокац\w*|relocat\w*)",
    re.IGNORECASE,
)
_PVZ_RELOC_ORIGIN_RE = re.compile(
    r"(?:переезд\w*|переехать|переезж\w*)[\s\w]{0,15}?\bиз\s+([а-яё\-]+)",
    re.IGNORECASE,
)
_PVZ_ACTIVITY_YEAR_RE = re.compile(
    r"(?:обновлен\w*|был[аи]?|размещен\w*|опубликован\w*|активн\w*|"
    r"дата\s+(?:публикации|обновления)).{0,45}?(20\d{2})",
    re.IGNORECASE,
)
_AGE_TOKEN_RE = re.compile(r"\b(\d{1,2})\s*(?:год|года|лет)\b", re.IGNORECASE)
_BIRTH_YEAR_RE = re.compile(
    r"\b(19\d{2}|20\d{2})\s*(?:г\.?\s*р\.?|года\s+рождения|год\s+рождения)",
    re.IGNORECASE,
)
_SALARY_AMOUNT_RE = re.compile(
    r"(\d[\d\s\xa0]{2,})\s*(?:₽|руб\.?|р\.)", re.IGNORECASE
)
_PVZ_VACANCY_TEXT_MARKERS = ("требуется", "мы предлагаем", "условия работы")
_PVZ_CATALOG_TEXT_MARKERS = (
    "база резюме",
    "найдено резюме",
    "резюме в ",
    "резюме на должность",
    "свежие резюме",
    "поиск резюме",
    "каталог резюме",
    "объявлений о резюме",
    "подборка актуальных резюме",
)
_PVZ_VACANCY_URL_RE = re.compile(
    r"/vacanc(?:y|ies)(?:/|$)|/vakansii(?:/|$)|/resumes(?:/|[?#]|$)",
    re.IGNORECASE,
)
_DEDUP_PLACEHOLDER_NAMES = {"", "кандидат", "без имени", "резюме", "без названия"}
_DEDUP_BAD_NAME_PREFIXES = (
    "оператор", "продавец", "кассир", "администратор", "менеджер", "пвз",
    "пункт", "выдач", "резюме", "wildberries", "ozon", "озон", "директор",
    "руководит", "специалист", "сотрудник", "требуется", "вакансия", "работа",
    "опыт", "ищу", "готов",
)
_LEADING_NAME_RE = re.compile(
    r"^\s*([А-ЯЁ][а-яё]{2,}\s+[А-ЯЁ][а-яё]{2,})(?:\s+[А-ЯЁ][а-яё]\.?)?\s*(?:,|—|–|-|\|)"
)


def _norm_lower(value: Any) -> str:
    return (
        str(value or "")
        .replace("\xa0", " ")
        .replace("&nbsp;", " ")
        .replace("ё", "е")
        .lower()
    )


def is_pvz_geographically_valid(
    item: dict[str, Any], target_city: Optional[str]
) -> bool:
    """Strict PVZ residence check: target city or its commuter suburbs only.

    Accepts candidates living in ``target_city`` or a known commuter suburb from
    ``cities.REGIONAL_SUBURBS`` (Ангарск/Шелехов/Усолье-Сибирское for Иркутск,
    Химки/Мытищи/Балашиха/Люберцы for Москва, Бердск for Новосибирск, Верхняя
    Пышма for Екатеринбург). Always rejects distant cities even when the resume
    says "готов к переезду" / "переезд возможен".
    """
    if not target_city:
        return True
    text = clean_text(
        " ".join(str(item.get(f) or "") for f in ("title", "about", "location", "city_text"))
    ) or ""
    lowered = _norm_lower(text)
    candidate_city_raw = str(item.get("city") or "").strip()
    candidate_city = (
        cities.extract_city(candidate_city_raw) or cities._canonical(candidate_city_raw)
        if candidate_city_raw
        else None
    )
    target_canon = cities._canonical(str(target_city))

    # 1. Explicit residence in the profile/snippet text is the strongest proof.
    residence_city = cities.extract_residence_city(text)
    if residence_city:
        return cities.is_same_region_or_suburb(target_city, residence_city)

    # 2. Structured candidate city differing from target (e.g. HH area.name).
    if candidate_city and candidate_city != target_canon:
        if not cities.is_same_region_or_suburb(target_city, candidate_city):
            return False

    # 3. City mentions in text, ignoring relocation destinations.
    mentioned = cities.extract_all_cities(text, exclude_relocation_targets=True)
    local_mentions = [
        c for c in mentioned if cities.is_same_region_or_suburb(target_city, c)
    ]
    distant_mentions = [
        c for c in mentioned if not cities.is_same_region_or_suburb(target_city, c)
    ]
    relocation = bool(_PVZ_RELOC_RE.search(lowered))

    if distant_mentions and not local_mentions:
        return False
    # Distant city + relocation willingness, even if a local city was mentioned
    # incidentally (e.g. previous job location).
    if distant_mentions and relocation:
        return False

    origin = _PVZ_RELOC_ORIGIN_RE.search(lowered)
    if origin:
        origin_cities = cities.extract_all_cities(origin.group(1))
        if origin_cities and not cities.is_same_region_or_suburb(
            target_city, origin_cities[0]
        ):
            return False

    # Pure relocation claim with no local residence evidence anywhere.
    if relocation and not local_mentions and not candidate_city:
        return False
    return True


def candidate_salary(item: dict[str, Any]) -> Optional[int]:
    """Extract expected salary (RUB) from the salary field or title/about text."""
    raw = item.get("salary")
    if isinstance(raw, dict):
        raw = raw.get("amount")
    if isinstance(raw, (int, float)) and raw > 0:
        return int(raw)
    if raw is not None and not isinstance(raw, (dict, list)):
        val = to_int(raw)
        if val and val >= 1000:
            return val
    text = f"{item.get('title') or ''} {item.get('about') or ''}"
    match = _SALARY_AMOUNT_RE.search(text)
    if match:
        val = to_int(match.group(1))
        if val and val >= 1000:
            return val
    return None


def candidate_age(item: dict[str, Any]) -> Optional[int]:
    """Extract candidate age without confusing 'опыт N лет' with age."""
    raw = item.get("age")
    if isinstance(raw, (int, float)) and 0 < int(raw) < 100:
        return int(raw)
    if isinstance(raw, str) and raw.strip().isdigit():
        val = int(raw.strip())
        if 0 < val < 100:
            return val
    text = f"{item.get('title') or ''} {item.get('about') or ''}".replace("\xa0", " ")
    lowered = text.lower()
    for match in _AGE_TOKEN_RE.finditer(text):
        ctx = lowered[max(0, match.start() - 40):match.start()]
        tail = lowered[match.end():match.end() + 18]
        if "возраст" not in ctx:
            if any(
                marker in ctx
                for marker in ("опыт", "стаж", "работал", "проработал", "трудовой", "работы")
            ):
                continue
            if "опыт" in tail or "стаж" in tail:
                continue
        val = int(match.group(1))
        if 14 <= val <= 85:
            return val
    return None


def candidate_is_under_18(item: dict[str, Any]) -> bool:
    """True when the candidate is known to be younger than 18 (PVZ requires 18+)."""
    raw = item.get("age")
    if isinstance(raw, (int, float)) and 0 < int(raw) < 18:
        return True
    if isinstance(raw, str) and raw.strip().isdigit() and 0 < int(raw.strip()) < 18:
        return True
    age = candidate_age(item)
    if age is not None and 14 <= age < 18:
        return True
    text = f"{item.get('title') or ''} {item.get('about') or ''}"
    for match in _BIRTH_YEAR_RE.finditer(text):
        age_from_birth = datetime.now(timezone.utc).year - int(match.group(1))
        if 0 <= age_from_birth < 18:
            return True
    return False


def pvz_salary_within_budget(
    item: dict[str, Any], filters: dict[str, Any], max_ratio: float = 1.15
) -> bool:
    """Allow unspecified salary or up to budget * 1.15; reject inflated demands.

    Reads the employer budget from ``salary_max`` (bot form) or ``budget``.
    """
    raw_budget = filters.get("salary_max")
    if raw_budget is None:
        raw_budget = filters.get("budget")
    budget = (
        int(raw_budget)
        if isinstance(raw_budget, (int, float)) and raw_budget > 0
        else to_int(raw_budget)
    )
    if not budget or budget <= 0:
        return True
    salary = candidate_salary(item)
    if salary is None:
        return True
    # max_ratio defaults to 1.15 == 23/20 (exact integer math, no float rounding).
    num, den = 23, 20
    if max_ratio != 1.15:
        return salary <= budget * max_ratio + 1e-9
    return salary * den <= budget * num


def pvz_latest_activity_year(item: dict[str, Any]) -> Optional[int]:
    """Latest explicit resume activity/update year (ignores work-history years)."""
    years: list[int] = []
    raw_year = item.get("last_active_year")
    if isinstance(raw_year, int) and 1990 < raw_year < 2100:
        years.append(raw_year)
    elif isinstance(raw_year, str) and raw_year.strip().isdigit():
        val = int(raw_year.strip())
        if 1990 < val < 2100:
            years.append(val)
    text = clean_text(f"{item.get('title') or ''} {item.get('about') or ''}") or ""
    for match in _PVZ_ACTIVITY_YEAR_RE.finditer(text):
        years.append(int(match.group(1)))
    return max(years) if years else None


def is_pvz_stale(item: dict[str, Any]) -> bool:
    """True when known last activity is outside the 2024-2026 window (<2024 stale)."""
    year = pvz_latest_activity_year(item)
    if year is None:
        return False
    max_year = max(2026, datetime.now(timezone.utc).year)
    return year < 2024 or year > max_year


def has_pvz_garbage_markers(item: dict[str, Any]) -> bool:
    """True for employer vacancies or catalog/listing pages (text or URL)."""
    url = str(item.get("resume_url") or "")
    if _PVZ_VACANCY_URL_RE.search(url):
        return True
    text = _norm_lower(
        " ".join(str(item.get(f) or "") for f in ("title", "name", "about"))
    )
    if any(m in text for m in _PVZ_VACANCY_TEXT_MARKERS):
        return True
    if any(m in text for m in _PVZ_CATALOG_TEXT_MARKERS):
        return True
    return False


def is_pvz_filler(item: dict[str, Any]) -> bool:
    """True for empty / 2-word filler profiles with no real detail or PVZ facts."""
    if candidate_salary(item) is not None:
        return False
    exp = item.get("experience_years")
    if isinstance(exp, (int, float)) and exp > 0:
        return False
    if item.get("skills"):
        return False
    about = clean_text(item.get("about")) or ""
    title = clean_text(item.get("title")) or ""
    words = about.split()
    if not words:
        return True
    if title and len(words) <= 3 and _norm_lower(about) == _norm_lower(title):
        return True
    if len(words) <= 2:
        # A short search-index snippet like "Wildberries" or "ПВЗ Ozon" paired
        # with a real resume title carries concrete PVZ/brand evidence — it is
        # NOT an empty 2-word filler card (Serper pre-filter already matched it).
        if title and has_pvz_mention(about):
            return False
        return True
    return False


# --- Strict PVZ role quality: direct PVZ/WB/Ozon + transferable skills ONLY ----
# Used by BOTH aggregator._passes_pvz_strict (pre-LLM) and llm_service._is_pvz_eligible
# / score_resumes (LLM gate). Non-PVZ searches never call these helpers.

# Unrelated profession words, word-boundary matched with explicit case endings so
# surnames like "Поваров"/"Механиков" or phrases like "водительские права" never
# false-positive. Checked ONLY on the candidate's profession scope (title + name,
# plus the snippet's opening role clause when the title itself has no allowed role),
# never on the full body — a ПВЗ operator's duties legitimately mention receiving
# goods "от водителей" or interacting with couriers.
_PVZ_UNRELATED_PROFESSION_RE = re.compile(
    r"(?:"
    r"\bводител(?:ь|я|ю|ем|е|и|ей|ям|ями|ях)\b|"
    r"\bповар(?:а|у|ом|е|ы)?\b|\bпекар(?:ь|я|ю|ем|е)?\b|\bкондитер(?:а|у|ом|е|ы)?\b|\bсушист(?:а|у|ом|е|ы)?\b|"
    r"\bстроител(?:ь|я|ю|ем|е|и|ей)?\b|\bсварщик(?:а|у|ом|е|и)?\b|\bмаляр(?:а|у|ом|е|ы)?\b|"
    r"\bштукатур(?:а|у|ом|е|ы)?\b|\bкаменщик(?:а|у|ом|е|и)?\b|\bплотник(?:а|у|ом|е|и)?\b|\bпрораб(?:а|у|ом|е)?\b|"
    r"\bпрограммист(?:а|у|ом|е|ы)?\b|\bразработчик(?:а|у|ом|е|и)?\b|\bтестировщик(?:а|у|ом|е|и)?\b|"
    r"\bdevops\b|\bсисадмин\w*|\bсистемн\w*\s+администратор\w*|\bit[-\s]специалист\w*|"
    r"\bбухгалтер(?:а|у|ом|е|ы)?\b|\bюрист(?:а|у|ом|е|ы)?\b|\bюрисконсульт\w*|"
    r"\bврач(?:а|у|ом|е|и)?\b|\bмедсестр\w*|\bфельдшер\w*|\bучител(?:ь|я|ю|ем|е|и)\b|"
    r"\bпреподавател(?:ь|я|ю|ем|е|и)\b|"
    r"\bэлектрик(?:а|у|ом|е|и)?\b|\bсантехник(?:а|у|ом|е|и)?\b|\bавтослесар(?:ь|я|ю|ем|е|и)\b|"
    r"\bавтомеханик\w*|\bслесар(?:ь|я|ю|ем|е|и)\b|\bтокар(?:ь|я|ю|ем|е|и)\b|\bмеханик(?:а|у|ом|е|и)?\b|"
    r"\bинженер\w*|\bметаллург\w*|\bфрезеровщик\w*|\bштамповщик\w*|\bлитейщик\w*|"
    r"\bрабоч(?:ий|его|ему|им|ем)\s+(?:на\s+)?(?:завод\w*|производств\w*)|"
    r"колл[-\s]?центр\w*|call[-\s]?(?:центр|center)\w*|"
    r"оператор\w*\s+(?:станк\w*|чпу|котельн\w*|погрузчик\w*|экскаватор\w*|"
    r"трактор\w*|комбайн\w*|кранов\w*|крана\b|краны\b|производств\w*|"
    r"линии?\s+производств\w*)"
    r")",
    re.IGNORECASE,
)

# Seller-account / marketplace-account managers are NOT pickup-point staff even
# when their snippet mentions Wildberries or Ozon. Bare "маркетплейс" (e.g. "склад
# маркетплейса") is intentionally NOT a ban — only manager/specialist roles.
_PVZ_SELLER_ACCOUNT_RE = re.compile(
    r"(?:"
    r"менеджер\w*(?:\s+[\w-]+){0,3}\s+(?:маркетплейс\w*|селлер\w*)|"
    r"маркетплейс\w*[^.,;]{0,25}менеджер\w*|"
    r"аккаунт[-\s]?менеджер\w*|account\s+manager\w*|"
    r"селлер[-\s]менеджер\w*|seller\s+manager\w*|"
    r"специалист\w*\s+по\s+(?:маркетплейс\w*|селлерам)"
    r")",
    re.IGNORECASE,
)

# B2B / wholesale SALES roles (not wholesale-warehouse goods receiving).
_PVZ_B2B_HEAD_RE = re.compile(
    r"(?:\bb2b\b|\bв2в\b|\bменеджер\w*\s+по\s+продаж\w*|"
    r"\bменеджер\w*\s+по\s+оптов\w*|\bоптов\w+\s+продаж\w*|\bключев\w*\s+клиент\w*)",
    re.IGNORECASE,
)

# Pickup-point desk work (NOT door-to-door "доставка") that can make a courier
# background relevant to a ПВЗ counter.
_PVZ_PICKUP_WORK_RE = re.compile(
    r"(?:\bпвз|пункт\w*\s+выдач\w*|выдач\w*\s+заказ\w*)",
    re.IGNORECASE,
)
_PVZ_COURIER_RE = re.compile(
    r"(?:\bкурьер(?:а|у|ом|е|ы)?\b|\bдоставщик(?:а|у|ом|е|и)?\b)",
    re.IGNORECASE,
)

# Allowed transferable pickup-point skill keywords (plus direct PVZ terms handled
# by has_pvz_mention). Operates on ё->е normalised lowercase text so "приёмка"
# matches via "приемк".
_PVZ_TRANSFERABLE_RE = re.compile(
    r"(?:продав\w*|кассир\w*|\bкасс[аы]\b|администратор\w*|оператор\w*|кладовщ\w*|"
    r"комплектовщик\w*|сборщик\w*\s+заказ\w*|сборк\w*\s+заказ\w*|"
    r"подбор\w*\s+заказ\w*|пикер\w*|выкладк\w*|торгов\w*\s+зал\w*|консультант\w*|"
    r"приемк\w*|прием\w*\s+товар\w*|выдач\w*\s+заказ\w*|пункт\w*\s+выдач\w*|"
    r"менеджер\w*\s+по\s+работе\s+с\s+клиент\w*)",
    re.IGNORECASE,
)


def _pvz_role_texts(item: dict[str, Any]) -> tuple[str, str, str]:
    """Return (title_norm, headline_norm, full_norm) with ё->е and clean spaces."""
    title_norm = _norm_lower(item.get("title"))
    name_norm = _norm_lower(item.get("name"))
    raw_skills = item.get("skills") or []
    if isinstance(raw_skills, (list, tuple, set)):
        skills_norm = " ".join(
            str(s.get("name") or "") if isinstance(s, dict) else str(s or "")
            for s in raw_skills
        )
    else:
        skills_norm = str(raw_skills)
    skills_norm = _norm_lower(skills_norm)
    about_norm = _norm_lower(item.get("about"))
    headline = re.sub(r"\s+", " ", f"{title_norm} {name_norm}").strip()
    full = re.sub(r"\s+", " ", f"{headline} {about_norm} {skills_norm}").strip()
    return title_norm, headline, full


def has_pvz_unrelated_role(item: dict[str, Any]) -> bool:
    """True when the candidate's stated profession is outside PVZ/adjacent roles.

    Used on its own by pre-fetch skipping (where a non-descript title such as
    "Резюме" may still hide a PVZ body), and by ``is_pvz_role_eligible``.
    """
    title_norm, headline, full = _pvz_role_texts(item)
    about_norm = _norm_lower(item.get("about"))
    about_head = re.split(r"[.,;|•\n]", about_norm, maxsplit=1)[0].strip()[:80]
    title_has_allowed_hint = has_pvz_mention(title_norm) or bool(
        _PVZ_TRANSFERABLE_RE.search(title_norm)
    )
    scope = (
        headline
        if title_has_allowed_hint
        else f"{headline} {about_head}".strip()
    )

    if _PVZ_SELLER_ACCOUNT_RE.search(scope) or _PVZ_B2B_HEAD_RE.search(scope):
        return True
    if _PVZ_UNRELATED_PROFESSION_RE.search(scope):
        return True
    if _PVZ_COURIER_RE.search(scope) and not _PVZ_PICKUP_WORK_RE.search(full):
        return True
    return False


def is_pvz_direct_experience(item: dict[str, Any]) -> bool:
    """True for direct PVZ / pickup-point / Wildberries / WB / Ozon evidence.

    These candidates belong in the 8-10/10 scoring tier ahead of transferable
    retail/cashier/goods-receiving candidates (6-8/10).
    """
    _title_norm, _headline, full = _pvz_role_texts(item)
    return has_pvz_mention(full)


def is_pvz_role_eligible(item: dict[str, Any]) -> bool:
    """Strict PVZ profession gate: direct PVZ/WB/Ozon OR transferable skills ONLY.

    Allowed: direct ПВЗ / пункт выдачи / Wildberries / WB / Ozon experience, or
    transferable pickup-point skills — retail seller/cashier (продавец, кассир),
    order pickup/dispatch (выдача заказов, пункт выдачи), warehouse/goods receiving
    (кладовщик, приёмка), customer-service administrator (администратор,
    менеджер по работе с клиентами), operator.

    Strictly rejected even if their snippet mentions Wildberries/Ozon/маркетплейс:
    drivers (водитель), couriers without pickup-point work, mechanics, factory/
    metal workers, engineers, cooks, builders, IT, B2B / wholesale sales,
    marketplace seller-account managers (менеджер маркетплейсов / селлеров), and
    unrelated machine/call-centre operators.
    """
    if has_pvz_unrelated_role(item):
        return False
    _title_norm, _headline, full = _pvz_role_texts(item)
    if has_pvz_mention(full):
        return True
    return bool(_PVZ_TRANSFERABLE_RE.search(full))


def _clean_name_key(raw_name: Any) -> Optional[str]:
    norm = re.sub(r"[^\w\s-]", " ", _norm_lower(raw_name))
    norm = re.sub(r"\s+", " ", norm).strip()
    if norm in _DEDUP_PLACEHOLDER_NAMES:
        return None
    tokens = re.split(r"[\s-]+", norm)
    if not tokens or len(tokens[0]) < 2:
        return None
    if any(tok.startswith(p) for tok in tokens for p in _DEDUP_BAD_NAME_PREFIXES):
        return None
    key_tokens = norm.split()[:2]
    if len(key_tokens) == 1 and len(key_tokens[0]) < 4:
        return None
    return " ".join(key_tokens)


def candidate_dedup_keys(item: dict[str, Any]) -> set[tuple]:
    """Normalized (name + city + age/salary) identity keys for cross-site dedup.

    Returns an empty set when no plausible person name is present, so anonymous
    cards never collapse into each other.
    """
    name_key = _clean_name_key(item.get("name"))
    if not name_key:
        for field in ("title", "about"):
            text = clean_text(item.get(field)) or ""
            match = _LEADING_NAME_RE.match(text)
            if match:
                name_key = _clean_name_key(match.group(1))
                if name_key:
                    break
    if not name_key:
        return set()

    city_raw = str(item.get("city") or "").strip()
    city_key = (
        cities.extract_city(city_raw) or cities._canonical(city_raw)
        if city_raw
        else ""
    )
    age = candidate_age(item)
    salary = candidate_salary(item)

    keys: set[tuple] = {(name_key, city_key, age, salary)}
    if age is not None:
        keys.add((name_key, city_key, "age", age))
    if salary is not None:
        keys.add((name_key, city_key, "sal", salary))
    return keys


def dedup_candidates(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop cross-site duplicate people by normalized (name+city+age/salary)."""
    seen_keys: set[tuple] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        keys = candidate_dedup_keys(item)
        if keys and (keys & seen_keys):
            continue
        seen_keys |= keys
        result.append(item)
    return result
