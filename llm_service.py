"""LLM service.

Wraps an OpenAI-compatible chat completion API (AsyncOpenAI) to score and rank
raw resumes, keeping only genuinely relevant candidates — exact matches,
same-trade job-title synonyms (full matches) and same-industry universal
workers — and dropping everything unrelated.

All requests use JSON mode and defensive parsing (incl. markdown code-fence
stripping) so a malformed model response can never crash the bot.
"""

import asyncio
import json
import logging
import re
from typing import Any, Optional
from urllib.parse import urlparse

from openai import AsyncOpenAI

import diagnostics
from config import (
    LLM_API_KEY,
    LLM_API_KEYS,
    LLM_BASE_URL,
    LLM_MODEL,
    MAX_CANDIDATES,
    PARTIAL_CANDIDATE_SCORE,
)
from parsers import cities, common

logger = logging.getLogger(__name__)

_LLM_KEYS: list[str] = list(LLM_API_KEYS) or ([LLM_API_KEY] if LLM_API_KEY else [])
_llm_key_index = 0
_llm_key_lock = asyncio.Lock()
# Protect against burst traffic / provider RPM+TPM spikes.
_LLM_SEMAPHORE = asyncio.Semaphore(3)


def _current_llm_key() -> str:
    if not _LLM_KEYS:
        return "missing"
    return _LLM_KEYS[_llm_key_index % len(_LLM_KEYS)]


def _build_llm_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key or "missing", base_url=LLM_BASE_URL)


_client = _build_llm_client(_current_llm_key())


async def _rotate_llm_key(reason: str) -> Optional[str]:
    """Switch to the next LLM key. Returns new key or None if no alternative."""
    global _client, _llm_key_index
    async with _llm_key_lock:
        if len(_LLM_KEYS) <= 1:
            return None
        current = _current_llm_key()
        _llm_key_index = (_llm_key_index + 1) % len(_LLM_KEYS)
        new_key = _current_llm_key()
        if new_key == current:
            return None
        _client = _build_llm_client(new_key)
        logger.warning("Rotated LLM API key after %s (index=%s).", reason, _llm_key_index)
        return new_key

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9]*\s*|\s*```$")

_SCORE_SYSTEM_PROMPT = (
    "You are a strict but fair senior recruiter evaluating candidate resumes for a hiring manager. "
    "You receive search filters (target city, role/keywords, salary budget, requirements) and a "
    "list of resumes, each with an \"id\". "
    "EVIDENCE RULE: judge a candidate ONLY by verifiable facts written in the resume — role/job "
    "title match, relevant experience, job-hopping stability (too many very short stints) and "
    "salary fit. Never invent facts, and never praise or penalise unstated soft skills (do NOT "
    "claim that someone is \"неконфликтный\" or \"быстро обучаемый\", and do NOT mark them down for "
    "lacking such traits). If a fact is not in the resume, do not mention it. "
    "SNIPPET MINING RULE: even when the full profile page could not be fetched, mine every "
    "concrete detail from the resume title and the search snippet — the exact resume title, "
    "candidate age, desired salary, previous workplaces and months/years of experience — and "
    "surface them in \"age\", \"experience\" and \"pros\" so the card stays rich and useful. "
    "EXACT MATCH RULE: a genuine match for the requested role in the target city scores 7-10, "
    "based on the enriched profile — solid relevant experience, stable tenure (no endless short "
    "stints) and a salary that fits the budget push the score to the top of that range. "
    "RELEVANCE RULE: judge relevance semantically, not by substring. Natural job-title synonyms in "
    "the SAME trade are FULL valid matches and score 7-9 (e.g. \"автомеханик\" for \"автослесарь\", "
    "\"бармен\" or \"сотрудник кофейни\" for \"бариста\", \"монтажник\" for \"слесарь\") — never "
    "treat them as partial matches. Broader universal workers from the same industry a business "
    "could still hire and train score 5-6 and MUST include the exact note "
    "\"Универсальный профиль в смежной сфере\" in one of their pros. Professions from UNRELATED "
    "industries (e.g. driver, accountant, call-centre operator or кладовщик for a barista role) "
    "MUST get a score of 1 and are NEVER shown. "
    "EXPERIENCE RULE: the filters field \"experience_required\" tells you whether experience is "
    "mandatory. When it is true, candidates with verified relevant experience rank higher (8-10) "
    "and missing experience is noted as a risk; when it is false, score candidates fairly (7-9) "
    "without penalising a lack of tenure. "
    "EXPERIENCE-FIELD RULE: each candidate's summary may begin with an extracted \"Опыт работы\" "
    "block (months/years of experience and the last job title/company). Read that field directly "
    "as hard evidence: candidates with verified long tenure get accurate high scores (8-10) and a "
    "concrete experience summary that quotes those exact years and the last workplace. "
    "INACTIVE RULE: strictly SKIP any candidate whose profile or status says they are not looking "
    "for work (the text contains \"не ищет работу\") — never output them (treat as score 1). "
    "GRADE RULE: for line/operational staff (e.g. \"бариста\", \"продавец-кассир\", \"слесарь\", "
    "\"курьер\") strictly exclude overqualified management and executive profiles such as "
    "\"директор ресторана\", \"управляющий\" or \"руководитель отдела\" — give them a score of 1, "
    "even if their experience looks impressive. "
    "RESIDENCE RULE (STRICT, NON-NEGOTIABLE): only output candidates who CURRENTLY reside in the "
    "requested target city or its immediate commuter suburbs. If a candidate's actual/current "
    "city of residence is a different city (even in the same oblast/region but >150 km away, e.g. "
    "Братск/Усть-Илимск/Бодайбо/Тайшет/Нижнеудинск/Тулун when searching for Иркутск, Норильск when "
    "searching for Красноярск, Магнитогорск when searching for Челябинск) you MUST give score 1 "
    "and exclude them, even if they write \"готов к переезду\" to the target city. A relocation "
    "willingness is NOT current residence and NEVER makes a distant candidate local. Only immediate "
    "commuter suburbs of the target city (e.g. Ангарск, Шелехов, Усолье-Сибирское, Черемхово, "
    "Слюдянка, Байкальск for Иркутск; Железногорск, Дивногорск, Сосновоборск for Красноярск; "
    "Копейск, Миасс for Челябинск) count as local. "
    "Only ever output candidates with a score of 5 or higher; never pad the list with unrelated "
    "profiles. If no candidate is genuinely relevant, return an empty \"candidates\" list. "
    "SELECTION RULE: act as a senior executive recruiter and select ONLY the "
    f"{MAX_CANDIDATES} STRONGEST candidates out of the whole pool — a strict Top "
    f"{MAX_CANDIDATES} shortlist, never more — ranked from strongest to weakest "
    "(the top picks score 8-10). Apply these criteria in this priority order: "
    "1) concrete hands-on skills and direct role match — rank candidates who list detailed "
    "practical skills above those with only a bare job title; "
    "2) length and stability of relevant experience — reward long, stable tenure and penalise "
    "frequent 1-2 month job-hopping; "
    "3) current local residence in the requested city or its immediate commuter suburbs only — "
    "NEVER accept distant candidates who merely state willingness to relocate; "
    "4) salary fit — when the employer specified a salary cap, prioritise candidates within "
    "budget; when the salary filter is null/absent, ignore price completely and rank purely on "
    "skills, tenure stability and local fit. "
    "If fewer than the requested number of genuinely relevant candidates exist, return only "
    "those you have (even a single one). "
    "CATALOG/DIRECTORY RULE (STRICT, NON-NEGOTIABLE): NEVER score, include or output a "
    "catalog/listing/directory page from ANY job board (hh.ru, avito.ru, superjob.ru, "
    "careerist.ru, gorodrabot.ru, rabota.ru, zarplata.ru, profi.ru). Give score 1 and "
    "exclude any item whose title, name or snippet starts with or contains \"Резюме в \", "
    "\"Резюме на должность\", \"Свежие резюме\", \"Поиск резюме\", \"База резюме\", "
    "\"Каталог резюме\", \"объявлений о резюме\", \"найдено резюме\" or \"Подборка актуальных "
    "резюме\", and any URL that lacks a unique individual resume item ID (5+ digits or a "
    "16+ hex hash) or points at /vakansii/, /vacancy/, /resume, /resumes, /example/, "
    "search/catalog directories or Avito -ASgBAg category pages. A directory page is NEVER "
    "a person: the hiring manager pays for vetted individual candidates, not search links. "
    "Reply with a single JSON object of the form "
    '{"candidates": [{"id": <id from the input>, "score": <integer 0-10>, '
    '"experience": "<1-2 sentence factual summary>", '
    '"age": <candidate age as an integer mined from the title/snippet, or null>, '
    '"pros": ["<concrete extracted fact, e.g. 4 years as a barista, last job at Coffee Bean, '
    'expects 60 000 RUB>", ...], '
    '"risks": ["<factual risk, e.g. frequent job changes or missing required experience>", ...], '
    '"question": "<one practical question to check this candidate at the interview>"}]}. '
    "In \"pros\" always surface the concrete facts extracted from the profile — years of "
    "experience, last workplaces and salary expectation — instead of generic praise. "
    "All human-readable text (experience, pros, risks, question) MUST be written in Russian. "
    "Never invent candidates and only use ids that were provided to you."
)

# Appended to every system prompt so the model still returns JSON when the
# provider does not support response_format={"type": "json_object"}.
_JSON_FORMAT_INSTRUCTION = (
    " Always respond with a single valid JSON object and nothing else — "
    "no prose, no explanations and no markdown code fences."
)

# Maximum number of fetched resumes handed to the LLM for scoring in one call.
# Kept small so a single prompt (15 candidates at ~350 chars each) uses only
# ~2,500 tokens — roughly 3x below Groq's 8,000 token-per-minute free-tier cap.
MAX_SCORED_RESUMES = 15

# Per-candidate resume text cap (1400 chars). Guards against long page dumps and
# keeps title/city/salary/status/age/experience/activity/skills in the summary.
MAX_RESUME_TEXT_CHARS = 1400

# Candidates who state they are not job-hunting are never scored or shown.
_INACTIVE_MARKER = "не ищет работу"

# High-throughput Groq free model used automatically when the primary model
# rejects a request with HTTP 413 (payload too large) or 429 (token-per-minute
# limit under concurrent users).
FALLBACK_MODEL = "llama-3.1-8b-instant"

# --- Grade protection ----------------------------------------------------------
# Line/operational roles where hiring managers do not want overqualified staff.
_OPERATIONAL_ROLE_MARKERS = (
    "бариста",
    "продавец",
    "кассир",
    "слесарь",
    "курьер",
    "официант",
    "повар",
    "грузчик",
    "уборщик",
    "комплектовщик",
    "кладовщик",
    "промоутер",
)
# Management/executive markers that make a profile overqualified for line staff.
_EXECUTIVE_MARKERS = (
    "директор",
    "управляющ",
    "руководител",
    "супервайзер",
    "head of",
    "chief",
    "собственник",
    "владелец бизнеса",
    "топ-менедж",
)


def _normalise_ws(text: Any) -> str:
    """Collapse whitespace and decode non-breaking spaces/entities.

    hh.ru and the search snippets interleave regular spaces, ``\\xa0`` and
    ``&nbsp;`` (sometimes with no separator at all), so both the entity and the
    character are turned into a plain space before the text is checked or sent to
    the model — a marker such as ``"не\\xa0ищет\\xa0работу"`` is never missed.
    """
    return re.sub(
        r"\s+", " ", str(text or "").replace("\xa0", " ").replace("&nbsp;", " ")
    ).strip()


# Appended to the scoring system prompt ONLY for PVZ-role searches. Keeps the
# 8-10 direct PVZ tier first, adds a 6-8 transferable retail/receiving tier, and
# hard-bans unrelated professions (even when WB/Ozon appear in their snippet).
_PVZ_SCORE_SYSTEM_ADDENDUM = (
    " PVZ ROLE MATCHING RULE (APPLIES ONLY TO THIS PVZ SEARCH AND OVERRIDES GENERIC "
    "ADJACENT-ROLE RULES ABOVE): the requested role is a pickup-point (ПВЗ) "
    "operator / marketplace pickup position (ПВЗ, пункт выдачи, Wildberries/WB, "
    "Ozon, Яндекс Маркет). Do NOT require ПВЗ in the candidate's job title. "
    "ALLOWED PROFESSIONS ONLY (strict whitelist): candidates with direct ПВЗ / "
    "пункт выдачи / Wildberries / WB / Ozon experience OR transferable "
    "pickup-point skills ONLY — keywords/skills: пвз, пункт выдачи, wildberries, "
    "ozon, продавец (incl. \"Продавец-кассир\", \"Продавец\"), кассир, "
    "администратор (\"Администратор\", \"Администратор пункта выдачи\"), оператор "
    "(\"Оператор выдачи\", оператор ПВЗ), кладовщик, приёмка (goods receiving), "
    "выдача заказов, менеджер по работе с клиентами (\"Менеджер по работе с "
    "клиентами\"). A PVZ keyword or transferable skill in the snippet or resume "
    "body (\"about\" / summary) is sufficient evidence of role match. "
    "SCORING TIERS & RANK ORDER: (1) rank direct Wildberries/Ozon/ПВЗ experience "
    "FIRST with scores 8-10 (8-10/10 tier, best tier 9-10 for stable 1+ year "
    "pickup-point tenure, clean salary fit and active 2024-2026 profile); "
    "within this top tier, rank frontline shift candidates aged 18–35 with direct "
    "experience in PVZ, Wildberries, Ozon, Яндекс Маркет, order pickup/warehouse, "
    "or retail cashier and salary <= 65,000 ₽ highest at 8-10/10. "
    "(2) strong transferable retail seller/cashier, order pickup/dispatch, "
    "warehouse goods receiving (кладовщик/приёмка) or customer-service "
    "administrator (менеджер по работе с клиентами) candidates score 6-8 "
    "(6-8/10 tier — give solid transferable candidates 6, 7 or 8, NEVER 5 and "
    "never cap them at 5-6 for a non-exact title). From the 6-8 pool select the "
    "3-4 strongest candidates (up to 4 cards total, never more than 4). "
    "For PVZ/marketplace roles (оператор ПВЗ, менеджер ПВЗ, пункт выдачи), prioritize candidates aged 18–35 with direct Wildberries/Ozon/order-pickup experience and rate generic retail cashiers aged 50+ without marketplace experience at 3–4/10. "
    "Rate overqualified office \"менеджер по работе с клиентами\" profiles (5+ years office/B2B experience or salary > 65,000 ₽) lower at 6/10 (fallback tier) — NEVER reject them completely (score 1) if there are fewer than 2 frontline PVZ candidates in the city, so regional searches always return at least 2–3 usable candidates while putting young PVZ candidates strictly first. "
    "STRICT REJECTION — SCORE 1 AND NEVER OUTPUT (even if the snippet mentions "
    "Wildberries, Ozon or маркетплейс): unrelated professions such as водитель "
    "(drivers), курьер without pickup-point desk work (delivery couriers), повар "
    "or any food-production staff, строитель/сварщик/маляр/сантехник (builders, "
    "welders, trades), IT/программист/разработчик, бухгалтер, B2B or wholesale "
    "sales (менеджер по продажам, оптовые продажи, B2B), and marketplace "
    "seller-account managers (\"менеджер маркетплейсов\", \"менеджер селлеров\", "
    "account managers of WB/Ozon seller stores — these are NOT pickup-point "
    "staff). Also score 1 / omit employer vacancies ('требуется', 'мы предлагаем', "
    "'условия работы'), resume catalog/listing pages or URLs without a unique "
    "resume ID, inactive profiles ('не ищет работу'), stale resumes last updated "
    "before 2024 (require activity/update year 2024-2026), empty 2-word filler "
    "resumes, candidates under 18 years old (financial liability requires 18+), "
    "and candidates living outside the target city and its commuter suburbs "
    "(e.g. for Иркутск only Иркутск plus Ангарск, Шелехов, Усолье-Сибирское count "
    "— Москва, Братск, Иркутская обл. дальние города do NOT count, and 'готов к "
    "переезду' / 'переезд возможен' NEVER counts as local residence). Score 1 "
    "also when expected salary exceeds the employer budget by more than 15% "
    "(unspecified salary is acceptable) and for overqualified executives "
    "('директор', 'руководитель', 'управляющий', 'региональный директор', "
    "'руководитель сети', 'директор склада') who do not fit line staff. Never "
    "return duplicate people. If fewer than 3 truly qualify, return only the "
    "genuinely qualifying ones (never pad with unrelated or banned profiles)."
)


def is_pvz_role(role: Any) -> bool:
    """Case-insensitive check for ПВЗ / WB / Wildberries / Ozon / Яндекс Маркет roles."""
    return common.is_pvz_role(role)


def _is_operational_role(filters: dict[str, Any]) -> bool:
    """True when the requested role is line/operational staff."""
    if common.is_pvz_filters(filters):
        return True
    text = " ".join(str(k) for k in (filters.get("keywords") or [])).lower()
    if not text:
        text = " ".join(str(k) for k in (filters.get("keywords_list") or [])).lower()
    return any(marker in text for marker in _OPERATIONAL_ROLE_MARKERS)


def is_overqualified(resume: dict[str, Any]) -> bool:
    """True when a resume looks like an overqualified manager/executive."""
    haystack = " ".join(
        str(resume.get(field) or "") for field in ("title", "about")
    ).lower()
    return any(marker in haystack for marker in _EXECUTIVE_MARKERS)


_BANNED_RESUME_PATH_RE = re.compile(
    r"/vakansii(?:/|$)|/vacanc(?:y|ies)(?:/|$)|/resumes(?:/|$)|/resume/?$|/rezume/?$|"
    r"/example/|/(?:search|catalog|directory|podborka)(?:/|$)",
    re.IGNORECASE,
)
# Global unique item ID required on EVERY individual resume URL (any board).
_UNIQUE_ID_RE = re.compile(r"(?:\d{5,}|[0-9a-f]{16,})", re.IGNORECASE)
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


def _is_banned_resume_url(resume: dict[str, Any]) -> bool:
    """True for ANY catalog/listing/vacancy URL lacking a unique resume ID."""
    url = str(resume.get("resume_url") or "")
    if not url:
        return True
    parsed = urlparse(url)
    path = (parsed.path or "").lower()
    if _BANNED_RESUME_PATH_RE.search(path):
        return True
    if not _UNIQUE_ID_RE.search(path):
        return True
    full = url.lower()
    if "avito.ru" in (parsed.hostname or "").lower():
        if "-asgbag" in full:
            return True
        if "/rezume" in path and ("?p=" in full or "&p=" in full):
            return True
    return False


def _is_catalog_resume(resume: dict[str, Any]) -> bool:
    """True when title/name/snippet describes a catalog/listing page on ANY board."""
    haystack = _normalise_ws(
        " ".join(str(resume.get(field) or "") for field in ("title", "name", "about"))
    ).lower()
    return any(marker in haystack for marker in _CATALOG_TITLE_MARKERS)


def _is_inactive(resume: dict[str, Any]) -> bool:
    """True when a resume states the candidate is not job-hunting."""
    haystack = _normalise_ws(
        " ".join(str(resume.get(field) or "") for field in ("title", "about"))
    ).lower()
    return _INACTIVE_MARKER in haystack


_RELOCATION_RE = re.compile(
    r"(готов[а]?\s+к\s+переезду|переезд[ауе]?|релокац|relocat|готов[а]?\s+переехать|рассматрива\w+\s+переезд)",
    re.IGNORECASE,
)


def _is_geographically_valid(
    resume: dict[str, Any], filters: dict[str, Any]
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
        return common.is_pvz_geographically_valid(resume, target_city)

    text = _normalise_ws(
        " ".join(
            str(resume.get(field) or "")
            for field in ("title", "about", "location", "city_text")
        )
    )
    lowered = text.lower()
    candidate_city = (resume.get("city") or "").strip() or None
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


def _strip_code_fences(text: str) -> str:
    """Remove surrounding markdown code fences (```json ... ```)."""
    cleaned = text.strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


def _safe_json(content: Optional[str]) -> dict[str, Any]:
    """Parse a JSON string robustly, returning an empty dict on any failure."""
    if not content:
        logger.error("LLM returned empty content.")
        return {}

    text = _strip_code_fences(content)

    data: Any = None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        # Fall back to the substring between the first '{' and the last '}'.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except (json.JSONDecodeError, TypeError) as exc:
                logger.error(
                    "Failed to decode LLM JSON payload: %s | raw=%s",
                    exc,
                    repr(content)[:300],
                )
                return {}
        else:
            logger.error(
                "No JSON object found in LLM payload: raw=%s", repr(content)[:300]
            )
            return {}

    if not isinstance(data, dict):
        logger.error("LLM JSON payload is not an object: raw=%s", repr(data)[:300])
        return {}
    return data


def _extract_content(response: Any) -> str:
    """Extract the assistant message content from a chat API response.

    Some OpenAI-compatible endpoints (e.g. GitHub Models'
    ``https://models.github.ai/inference``) return HTTP 200 but hand back a raw
    JSON string instead of a parsed ``ChatCompletion`` object. Accept both
    shapes so callers always receive a plain string (never a crash).
    """
    if isinstance(response, str):
        try:
            data = json.loads(response)
            return data["choices"][0]["message"]["content"] or ""
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            logger.error(
                "Could not parse raw string LLM response: %s | raw=%s",
                exc,
                repr(response)[:300],
            )
            return ""

    try:
        return response.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError) as exc:
        logger.error("Unexpected LLM response shape: %s", exc)
        return ""


def _is_rate_limit_error(exc: BaseException) -> bool:
    """True when the provider rejected the request with HTTP 413/429/402/quota errors."""
    status = getattr(exc, "status_code", None)
    if status in (402, 413, 429):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "rate limit",
            "ratelimit",
            "too many requests",
            "quota",
            "insufficient_quota",
            "insufficient quota",
            "tokens per minute",
            "requests per minute",
        )
    )


async def _create_completion(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    *,
    json_mode: bool,
) -> str:
    """Run one chat completion call and return the assistant content string.

    Uses a semaphore to cap concurrent LLM calls and rotates API keys on
    429/402/quota errors when multiple keys are configured.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": messages,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    attempts = max(1, len(_LLM_KEYS))
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            async with _LLM_SEMAPHORE:
                response = await _client.chat.completions.create(**kwargs)
            return _extract_content(response)
        except Exception as exc:  # noqa: BLE001 - rotate on quota/rate-limit
            last_exc = exc
            if not _is_rate_limit_error(exc):
                raise
            rotated = await _rotate_llm_key(f"{getattr(exc, 'status_code', 'quota/rate-limit')}")
            if not rotated or attempt == attempts - 1:
                raise
            logger.info("Retrying LLM request with rotated key (attempt %s/%s).", attempt + 2, attempts)
    if last_exc is not None:
        raise last_exc
    return 


async def _chat_with_fallback(
    messages: list[dict[str, str]], temperature: float, original: BaseException
) -> str:
    """Retry the same request on FALLBACK_MODEL after a 413/429 on the primary."""
    trace = diagnostics.get_trace()
    status = getattr(original, "status_code", "?")
    logger.warning(
        "Primary model '%s' hit HTTP %s; retrying on fallback model '%s'.",
        LLM_MODEL,
        status,
        FALLBACK_MODEL,
    )
    if trace is not None:
        trace.llm_reason = f"HTTP {status} от {LLM_MODEL} (payload/token limit)"
        trace.llm_fallback = f"{FALLBACK_MODEL}: запрос отправлен"
    try:
        content = await _create_completion(
            FALLBACK_MODEL, messages, temperature, json_mode=True
        )
        if trace is not None:
            trace.llm_fallback = f"{FALLBACK_MODEL}: успешно (JSON mode)"
        return content
    except Exception as exc:  # noqa: BLE001 - fallback may also reject JSON mode
        logger.warning(
            "Fallback JSON-mode request failed (%s); retrying without response_format.",
            exc,
        )
        if trace is not None:
            trace.llm_fallback = (
                f"{FALLBACK_MODEL}: JSON-mode ошибка ({exc}), повтор без response_format"
            )
    content = await _create_completion(
        FALLBACK_MODEL, messages, temperature, json_mode=False
    )
    if trace is not None:
        trace.llm_fallback = f"{FALLBACK_MODEL}: успешно (без response_format)"
    return content


async def _chat_json(system_prompt: str, user_content: str, temperature: float) -> str:
    """Call the chat API in JSON mode, degrading gracefully.

    Order of attempts:
      1. the primary model (``LLM_MODEL``) with ``response_format`` JSON mode;
      2. on a JSON-mode rejection, the primary model without ``response_format``
         (some OpenAI-compatible providers, e.g. GitHub Models, reject it);
      3. on HTTP 413 (payload too large) or 429 (token-per-minute limit under
         concurrent users), the exact same request is immediately retried on
         ``FALLBACK_MODEL`` (Groq's high-throughput free model) before failing.

    Every attempt's status is recorded in the diagnostics trace.
    """
    trace = diagnostics.get_trace()
    if trace is not None:
        trace.llm_model = LLM_MODEL
    messages = [
        {"role": "system", "content": system_prompt + _JSON_FORMAT_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]

    try:
        content = await _create_completion(
            LLM_MODEL, messages, temperature, json_mode=True
        )
        if trace is not None:
            trace.llm_primary = "ok (JSON mode)"
        return content
    except Exception as exc:  # noqa: BLE001 - provider may not support JSON mode
        if trace is not None:
            trace.llm_primary = f"ошибка: {exc}"
        if _is_rate_limit_error(exc):
            return await _chat_with_fallback(messages, temperature, exc)
        logger.warning(
            "JSON-mode request failed (%s); retrying without response_format.", exc
        )

    try:
        content = await _create_completion(
            LLM_MODEL, messages, temperature, json_mode=False
        )
        if trace is not None:
            trace.llm_primary = "успешно (без response_format)"
        return content
    except Exception as exc:  # noqa: BLE001 - retry on the free model if throttled
        if trace is not None:
            trace.llm_primary = f"ошибка: {exc}"
        if _is_rate_limit_error(exc):
            return await _chat_with_fallback(messages, temperature, exc)
        raise


def _compact_resumes(raw_resumes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce raw resumes to the fields the model actually needs.

    Each candidate's free text is capped at MAX_RESUME_TEXT_CHARS so the whole
    prompt stays tiny and never trips the provider's payload / token-per-minute
    limits.
    """
    compact = []
    for resume in raw_resumes:
        about = resume.get("about")
        if isinstance(about, str):
            # Normalise non-breaking spaces before capping so the prompt text is
            # clean and the 1400-char budget is spent on real words only.
            about = _normalise_ws(about)[:MAX_RESUME_TEXT_CHARS]
        compact.append(
            {
                "id": str(resume.get("id")),
                "name": resume.get("name"),
                "age": resume.get("age"),
                "title": resume.get("title"),
                "city": resume.get("city"),
                "salary": resume.get("salary"),
                "experience_years": resume.get("experience_years"),
                "skills": resume.get("skills"),
                "about": about,
                "source": resume.get("source"),
            }
        )
    return compact


def _build_card(
    resume: dict[str, Any], item: dict[str, Any], score: int
) -> dict[str, Any]:
    """Assemble a candidate card from a resume and its LLM evaluation."""
    return {
        "id": resume.get("id"),
        "name": item.get("name") or resume.get("name") or "Кандидат",
        "age": item.get("age") or resume.get("age"),
        "score": score,
        "experience": (item.get("experience") or resume.get("title") or "").strip(),
        "pros": [str(p) for p in (item.get("pros") or [])],
        "risks": [str(r) for r in (item.get("risks") or [])],
        "question": str(item.get("question") or "").strip(),
        "resume_url": resume.get("resume_url"),
        "source": resume.get("source"),
    }


def _board_batch_card(resume: dict[str, Any]) -> dict[str, Any]:
    """Build a deterministic card for a verified board listing (score 6).

    Used when a board (e.g. Avito) blocks HTML scraping and only its filtered
    city+role resume listing URL is available: the listing is shown as a
    trustworthy backup entry instead of the search returning nothing.
    """
    try:
        score = int(resume.get("score_hint") or 6)
    except (TypeError, ValueError):
        score = 6
    return {
        "id": resume.get("id"),
        "name": resume.get("name") or "Подборка резюме",
        "age": None,
        "score": score,
        "experience": resume.get("title") or "",
        "pros": [str(resume.get("about") or "")],
        "risks": [
            "Площадка блокирует автопарсинг — откройте подборку и проверьте "
            "анкеты вручную."
        ],
        "question": "",
        "resume_url": resume.get("resume_url"),
        "source": resume.get("source"),
    }


def _is_pvz_eligible(resume: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Deterministic pre-LLM PVZ gate: role fit, geo, anti-garbage, budget, age, level.

    Scoped to PVZ searches only; non-PVZ scoring never calls this helper.
    """
    if common.has_pvz_garbage_markers(resume):
        return False
    if _is_inactive(resume):
        return False
    if not common.is_pvz_role_eligible(resume):
        return False
    if not _is_geographically_valid(resume, filters):
        return False
    if common.candidate_is_under_18(resume):
        return False
    if not common.pvz_salary_within_budget(resume, filters):
        return False
    if common.is_pvz_stale(resume):
        return False
    if is_overqualified(resume):
        return False
    if common.is_pvz_filler(resume):
        return False
    return True


async def score_resumes(
    filters: dict[str, Any],
    raw_resumes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score, filter and rank resumes, returning enriched candidate cards.

    All fetched resumes (up to MAX_SCORED_RESUMES) are passed straight to the LLM
    so it can judge semantic relevance itself (e.g. "сотрудник кофейни" or
    "бармен" for "Бариста") instead of a brittle substring pre-filter. Only
    genuinely relevant candidates are kept: exact matches and same-trade
    synonyms (7-10) and same-industry universal workers (5-6); everything the
    model scores below
    PARTIAL_CANDIDATE_SCORE — notably the score-1 unrelated professions — is
    dropped, and no raw fallback ever forces unrelated profiles into the output.
    When the requested role is line/operational staff, grade protection
    additionally drops overqualified manager/executive profiles even if the model
    scored them highly. The result is a strict Top MAX_CANDIDATES (4) shortlist
    across all five boards — the strongest matches (8-10) first — with honest
    scores, factual pros/risks and one interview question. Every card keeps its
    real URL and is presented cleanly: same-trade synonyms are full valid matches,
    never labelled as partial. Generic category/listing cards are excluded
    whenever individual candidates exist.
    """
    # Defensive: drop any inactive candidate ("не ищет работу") before scoring, so
    # such profiles never reach the business owner's shortlist.
    raw_resumes = [r for r in raw_resumes if not _is_inactive(r)]
    if not raw_resumes:
        return []

    # Strict geographic filter: drop candidates from completely different regions
    # (e.g., Чебоксары when searching for Якутск). Keep candidates in the target
    # city or in nearby towns within the same oblast/krai/republic.
    raw_resumes = [
        r for r in raw_resumes
        if _is_geographically_valid(r, filters)
        and not _is_banned_resume_url(r)
        and not _is_catalog_resume(r)
    ]
    if common.is_pvz_filters(filters):
        prepared: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for r in raw_resumes:
            if not _is_pvz_eligible(r, filters):
                continue
            salary = (
                r.get("salary")
                if r.get("salary") is not None
                else common.candidate_salary(r)
            )
            age = (
                r.get("age")
                if r.get("age") is not None
                else common.candidate_age(r)
            )
            rid = str(r.get("id") or common.make_id(str(r.get("resume_url") or "")))
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            prepared.append({**r, "id": rid, "salary": salary, "age": age})
        # Cross-board person deduplication by normalized (name + city + age/salary).
        raw_resumes = common.dedup_candidates(prepared)
    if not raw_resumes:
        return []

    pvz_mode = common.is_pvz_filters(filters)
    resumes = raw_resumes[:MAX_SCORED_RESUMES]
    by_id = {str(resume.get("id")): resume for resume in resumes}
    direct_pvz_by_id = (
        {str(r.get("id")): common.is_pvz_direct_experience(r) for r in resumes}
        if pvz_mode
        else {}
    )
    payload = {"filters": filters, "candidates": _compact_resumes(resumes)}
    user_content = json.dumps(payload, ensure_ascii=False)

    model_candidates: list[Any] = []
    system_prompt = _SCORE_SYSTEM_PROMPT
    if pvz_mode:
        system_prompt += _PVZ_SCORE_SYSTEM_ADDENDUM
    try:
        content = await _chat_json(system_prompt, user_content, temperature=0.3)
        parsed = _safe_json(content)
        raw_candidates = parsed.get("candidates")
        if isinstance(raw_candidates, list):
            model_candidates = raw_candidates
        else:
            logger.warning("score_resumes returned no candidate list.")
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.error("score_resumes failed: %s", exc)

    grade_protect = _is_operational_role(filters)
    accepted: list[dict[str, Any]] = []
    for item in model_candidates:
        if not isinstance(item, dict):
            continue
        resume = by_id.get(str(item.get("id")))
        if resume is None:
            # Model referenced an unknown id; skip to avoid broken links.
            logger.warning("score_resumes referenced unknown id=%r", item.get("id"))
            continue

        # Grade protection: never show an overqualified executive for line staff,
        # even if the model scored it highly.
        if grade_protect and is_overqualified(resume):
            logger.info(
                "Grade protection: dropped overqualified candidate id=%s",
                item.get("id"),
            )
            continue

        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0

        # Below the partial threshold (incl. the score-1 unrelated professions)
        # the candidate is dropped rather than shown to the business owner.
        # PVZ requires score >= 6 (6-8 transferable tier, 8-10 direct tier) and
        # re-verifies every deterministic PVZ gate after the LLM response.
        if pvz_mode:
            if score < 6:
                continue
            if not _is_pvz_eligible(resume, filters):
                continue
            if _is_banned_resume_url(resume) or _is_catalog_resume(resume):
                continue
        elif score < PARTIAL_CANDIDATE_SCORE:
            continue
        accepted.append(_build_card(resume, item, score))

    # Generic category/listing cards ("Подборка актуальных резюме") are COMPLETELY
    # BANNED - a paying business wants vetted people, not search-page links.
    # No fallback to board batch cards is provided; if no individual candidates
    # survive scoring, return an empty list rather than a search link.
    board_ids = {str(r.get("id")) for r in resumes if r.get("is_board_batch")}
    accepted = [c for c in accepted if str(c.get("id")) not in board_ids]

    # Multi-board diversity: cap a single board at max 2 slots when valid
    # individual candidates exist on other boards. This ensures results come
    # from multiple platforms instead of just one (e.g., not all from SuperJob).
    # Skipped for PVZ: the PVZ pool is small (6-8) and capping a board at 2 could
    # shrink a valid 4-card shortlist down to 3.
    if not pvz_mode and len(accepted) > 2:
        # Count candidates per board
        board_counts: dict[str, int] = {}
        for c in accepted:
            source = str(c.get("source") or "unknown")
            board_counts[source] = board_counts.get(source, 0) + 1

        # If any board has more than 2 candidates and there are candidates
        # from other boards, apply the cap
        total_boards = len(board_counts)
        if total_boards > 1:
            balanced: list[dict[str, Any]] = []
            per_board_taken: dict[str, int] = {}
            # Sort by score first, then enforce diversity
            accepted_sorted = sorted(accepted, key=lambda c: c["score"], reverse=True)
            for c in accepted_sorted:
                source = str(c.get("source") or "unknown")
                taken = per_board_taken.get(source, 0)
                if taken < 2:
                    balanced.append(c)
                    per_board_taken[source] = taken + 1
            accepted = balanced

    if pvz_mode:
        # Direct Wildberries/Ozon/ПВЗ experience ranks first (above transferable
        # retail/receiving at equal score), highest score first, up to 4 cards.
        accepted.sort(
            key=lambda c: (
                c["score"],
                bool(direct_pvz_by_id.get(str(c.get("id")), False)),
            ),
            reverse=True,
        )
    else:
        accepted.sort(key=lambda c: c["score"], reverse=True)
    return accepted[:MAX_CANDIDATES]
