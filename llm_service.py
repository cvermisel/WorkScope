"""LLM service.

Wraps an OpenAI-compatible chat completion API (AsyncOpenAI) to score and rank
raw resumes, keeping strong candidates and, when nothing clears the bar,
returning the closest partial matches instead of nothing.

All requests use JSON mode and defensive parsing (incl. markdown code-fence
stripping) so a malformed model response can never crash the bot.
"""

import json
import logging
import re
from typing import Any, Optional

from openai import AsyncOpenAI

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    MAX_CANDIDATES,
    MAX_PARTIAL_CANDIDATES,
    MIN_CANDIDATE_SCORE,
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
    "RELEVANCE RULE: judge relevance semantically, not by substring. Direct synonyms of the exact "
    "role score 7-10. Closely related roles that a business could still hire and train score 5-6 "
    "and MUST include the exact note \"Смежный опыт\" in one of their pros (for \"бариста\": "
    "\"бармен\", \"сотрудник кофейни\", \"продавец-кассир в кофейню\"; for \"слесарь\": "
    "\"монтажник\", \"механик\"). Give clearly unrelated professions (e.g. driver, accountant, "
    "call-centre operator) a score of 1 so they are excluded. "
    "GRADE RULE: for line/operational staff (e.g. \"бариста\", \"продавец-кассир\", \"слесарь\", "
    "\"курьер\") strictly exclude overqualified management and executive profiles such as "
    "\"директор ресторана\", \"управляющий\" or \"руководитель отдела\" — give them a score of 1, "
    "even if their experience looks impressive. "
    "NEVER return an empty list when relevant or related candidates exist — prefer showing related "
    "profiles over nothing. "
    f"Return the best 3 to {MAX_CANDIDATES} candidates (at least 3 when that many are available), "
    "ordered from best to worst. "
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
MAX_SCORED_RESUMES = 25

# Minimum number of candidates shown whenever real resumes were found, so the
# business owner never receives an empty result for a non-empty search.
MIN_OUTPUT_CANDIDATES = 3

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


async def _chat_json(system_prompt: str, user_content: str, temperature: float) -> str:
    """Call the chat API in JSON mode, transparently retrying without it.

    Some OpenAI-compatible providers (e.g. GitHub Models) reject
    ``response_format={"type": "json_object"}``. On such an API error we retry
    the exact same call without ``response_format``, relying on the explicit
    JSON instruction appended to the system prompt. Returns the raw content.
    """
    messages = [
        {"role": "system", "content": system_prompt + _JSON_FORMAT_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]
    try:
        response = await _client.chat.completions.create(
            model=LLM_MODEL,
            response_format={"type": "json_object"},
            temperature=temperature,
            messages=messages,
        )
        return _extract_content(response)
    except Exception as exc:  # noqa: BLE001 - provider may not support JSON mode
        logger.warning(
            "JSON-mode request failed (%s); retrying without response_format.", exc
        )
        response = await _client.chat.completions.create(
            model=LLM_MODEL,
            temperature=temperature,
            messages=messages,
        )
        return _extract_content(response)


def _compact_resumes(raw_resumes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce raw resumes to the fields the model actually needs."""
    compact = []
    for resume in raw_resumes:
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
                "about": resume.get("about"),
                "source": resume.get("source"),
            }
        )
    return compact


def _build_card(
    resume: dict[str, Any], item: dict[str, Any], score: int, partial: bool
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
        "partial": partial,
    }


def _factual_pros(resume: dict[str, Any]) -> list[str]:
    """Build concrete pros from the resume's own facts (no invention)."""
    pros: list[str] = []
    title = str(resume.get("title") or "").strip()
    if title:
        pros.append(f"Должность: {title}")
    years = resume.get("experience_years")
    if years:
        pros.append(f"Опыт работы: {years}")
    salary = resume.get("salary")
    if salary:
        pros.append(f"Ожидания по зарплате: {salary}")
    city = str(resume.get("city") or "").strip()
    if city:
        pros.append(f"Город: {city}")
    return pros


def _raw_card(resume: dict[str, Any], risk: str) -> dict[str, Any]:
    """Build a candidate card straight from a raw resume (no LLM involvement)."""
    return {
        "id": resume.get("id"),
        "name": resume.get("name") or "Кандидат",
        "age": resume.get("age"),
        "score": PARTIAL_CANDIDATE_SCORE,
        "experience": (resume.get("about") or resume.get("title") or "").strip(),
        "pros": _factual_pros(resume),
        "risks": [risk],
        "question": "",
        "resume_url": resume.get("resume_url"),
        "source": resume.get("source"),
        "partial": True,
    }


def _fallback_candidates(raw_resumes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee a non-empty result when the LLM is unavailable or unhelpful.

    Returns the first few raw resumes as partial matches so the user always sees
    real candidates with working links.
    """
    return [
        _raw_card(resume, "Оценено без участия ИИ — проверьте резюме вручную.")
        for resume in raw_resumes[:MAX_PARTIAL_CANDIDATES]
    ]


async def score_resumes(
    filters: dict[str, Any],
    raw_resumes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score, filter and rank resumes, returning enriched candidate cards.

    All fetched resumes (up to MAX_SCORED_RESUMES) are passed straight to the LLM
    so it can judge semantic relevance itself (e.g. "сотрудник кофейни" or
    "бармен" for "Бариста") instead of a brittle substring pre-filter. Candidates
    the model scores below PARTIAL_CANDIDATE_SCORE are dropped (notably the
    score-1 unrelated professions). When the requested role is line/operational
    staff, grade protection additionally drops overqualified manager/executive
    profiles even if the model scored them highly. The best up to MAX_CANDIDATES
    are returned with honest scores, factual pros/risks and one interview
    question; scores below MIN_CANDIDATE_SCORE are flagged as partial matches.

    A non-empty result is guaranteed whenever ``raw_resumes`` is non-empty: if
    fewer than MIN_OUTPUT_CANDIDATES clear the bar, the best remaining scored
    profiles are promoted to the 5/10 partial floor and, as a last resort, raw
    resumes are shown, so the business owner never gets an empty list for a
    non-empty search. Grade protection stays a hard filter, so an overqualified
    executive is never used to hit the minimum. Every card keeps its real URL.
    """
    if not raw_resumes:
        return []

    resumes = raw_resumes[:MAX_SCORED_RESUMES]
    by_id = {str(resume.get("id")): resume for resume in resumes}
    payload = {"filters": filters, "candidates": _compact_resumes(resumes)}
    user_content = json.dumps(payload, ensure_ascii=False)

    try:
        content = await _chat_json(_SCORE_SYSTEM_PROMPT, user_content, temperature=0.3)
        parsed = _safe_json(content)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.error("score_resumes failed: %s", exc)
        return _fallback_candidates(resumes)

    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        logger.warning("score_resumes returned no candidate list; using fallback.")
        return _fallback_candidates(resumes)

    grade_protect = _is_operational_role(filters)
    accepted: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    # Scored candidates that fell below the bar, kept so we can still guarantee a
    # non-empty result when nothing clears it.
    deferred: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for item in candidates:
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
        # the candidate is set aside rather than shown, but may still be used to
        # top up the guaranteed 3-5 result below.
        if score < PARTIAL_CANDIDATE_SCORE:
            deferred.append((score, resume, item))
            continue
        used_ids.add(str(resume.get("id")))
        accepted.append(
            _build_card(resume, item, score, partial=score < MIN_CANDIDATE_SCORE)
        )

    accepted.sort(key=lambda c: c["score"], reverse=True)

    # Guarantee the top 3-5 output whenever raw resumes exist: if too few clear
    # the bar, fill up with the best remaining scored profiles (honest score
    # raised to the 5/10 partial floor) and, as a last resort, raw resumes.
    if len(accepted) < MIN_OUTPUT_CANDIDATES:
        deferred.sort(key=lambda entry: entry[0], reverse=True)
        for _score, resume, item in deferred:
            if len(accepted) >= MIN_OUTPUT_CANDIDATES:
                break
            resume_id = str(resume.get("id"))
            if resume_id in used_ids:
                continue
            used_ids.add(resume_id)
            accepted.append(
                _build_card(resume, item, PARTIAL_CANDIDATE_SCORE, partial=True)
            )
        for resume in resumes:
            if len(accepted) >= MIN_OUTPUT_CANDIDATES:
                break
            resume_id = str(resume.get("id"))
            if resume_id in used_ids:
                continue
            # Grade protection remains a hard filter even for the top-up.
            if grade_protect and is_overqualified(resume):
                continue
            used_ids.add(resume_id)
            accepted.append(
                _raw_card(resume, "Оценено без участия ИИ — проверьте резюме вручную.")
            )

    return accepted[:MAX_CANDIDATES]
