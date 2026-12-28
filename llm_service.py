"""LLM service.

Wraps an OpenAI-compatible chat completion API (AsyncOpenAI) to score and rank
raw resumes, keeping only genuinely relevant candidates — exact matches,
same-trade job-title synonyms (full matches) and same-industry universal
workers — and dropping everything unrelated.

All requests use JSON mode and defensive parsing (incl. markdown code-fence
stripping) so a malformed model response can never crash the bot.
"""

import json
import logging
import re
from typing import Any, Optional

from openai import AsyncOpenAI

import diagnostics
from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    MAX_CANDIDATES,
    PARTIAL_CANDIDATE_SCORE,
)

logger = logging.getLogger(__name__)

_client = AsyncOpenAI(api_key=LLM_API_KEY or "missing", base_url=LLM_BASE_URL)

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
    "3) local residence in the requested city or its region — strongly prefer candidates who "
    "already live in the target city, and treat suburbs and smaller towns inside the SAME "
    "oblast/krai/region (e.g. Кунашак or Копейск when searching for Челябинск) as valid local "
    "residents with NO location penalty, mentioning the town name neutrally; only mark down "
    "candidates from a different region or those merely \"willing to relocate\"; "
    "4) salary fit — when the employer specified a salary cap, prioritise candidates within "
    "budget; when the salary filter is null/absent, ignore price completely and rank purely on "
    "skills, tenure stability and local fit. "
    "If fewer than the requested number of genuinely relevant candidates exist, return only "
    "those you have (even a single one). "
    "NEVER output a generic category or search-page card — any card whose title starts with "
    "\"Подборка актуальных резюме\" or that points at a board listing/search URL — whenever "
    "genuine individual candidate profiles are present: the hiring manager pays for vetted "
    "people, not search links. "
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

# Per-candidate resume text cap. Guards against index snippets and cached full
# text that are longer than the enrichment cap, keeping the prompt compact. The
# extracted "Опыт работы" block sits at the very top, so it survives this cap.
MAX_RESUME_TEXT_CHARS = 350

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


def _is_operational_role(filters: dict[str, Any]) -> bool:
    """True when the requested role is line/operational staff."""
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


def _is_inactive(resume: dict[str, Any]) -> bool:
    """True when a resume states the candidate is not job-hunting."""
    haystack = _normalise_ws(
        " ".join(str(resume.get(field) or "") for field in ("title", "about"))
    ).lower()
    return _INACTIVE_MARKER in haystack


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
    """True when the provider rejected the request with HTTP 413 or 429."""
    return getattr(exc, "status_code", None) in (413, 429)


async def _create_completion(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    *,
    json_mode: bool,
) -> str:
    """Run one chat completion call and return the assistant content string."""
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": messages,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = await _client.chat.completions.create(**kwargs)
    return _extract_content(response)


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
            trace.llm_primary = "успешно (JSON mode)"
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
            # clean and the 350-char budget is spent on real words only.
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

    resumes = raw_resumes[:MAX_SCORED_RESUMES]
    by_id = {str(resume.get("id")): resume for resume in resumes}
    payload = {"filters": filters, "candidates": _compact_resumes(resumes)}
    user_content = json.dumps(payload, ensure_ascii=False)

    model_candidates: list[Any] = []
    try:
        content = await _chat_json(_SCORE_SYSTEM_PROMPT, user_content, temperature=0.3)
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
        if score < PARTIAL_CANDIDATE_SCORE:
            continue
        accepted.append(_build_card(resume, item, score))

    # Generic category/listing cards ("Подборка актуальных резюме") are BANNED
    # whenever vetted individual candidates survive: a paying business wants
    # people, not search-page links. They are kept only as a last-resort verified
    # backup (score 6) when no individual candidate was accepted at all, so the
    # search never returns 0 results while real board listings exist.
    board_ids = {str(r.get("id")) for r in resumes if r.get("is_board_batch")}
    has_individual = any(str(c.get("id")) not in board_ids for c in accepted)
    accepted = [c for c in accepted if str(c.get("id")) not in board_ids]
    if board_ids and not has_individual:
        for resume in resumes:
            if resume.get("is_board_batch"):
                accepted.append(_board_batch_card(resume))

    accepted.sort(key=lambda c: c["score"], reverse=True)
    return accepted[:MAX_CANDIDATES]
