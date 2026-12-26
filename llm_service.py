"""LLM service.

Wraps an OpenAI-compatible chat completion API (AsyncOpenAI) to:
  * parse a free-text hiring request into structured JSON filters (with search
    synonyms);
  * score and rank raw resumes, keeping strong candidates and, when nothing
    clears the bar, returning the closest partial matches instead of nothing.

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

_PARSE_SYSTEM_PROMPT = (
    "You are a recruitment assistant for a B2B hiring bot. "
    "Extract structured search filters from a hiring manager's free-text request. "
    "Always reply with a single JSON object containing exactly these keys: "
    '"city" (string or null), '
    '"keywords" (array of strings: the role plus key skills), '
    '"keywords_list" (array of 2-3 short search phrases/synonyms to widen the '
    'search, e.g. ["бариста", "сотрудник кофейни", "продавец-кассир"]), '
    '"salary_max" (integer in RUB or null), '
    '"must_have" (array of strings: mandatory requirements), '
    '"red_flags" (array of strings: things to avoid). '
    "Do not add extra keys and do not add any commentary."
)

_SCORE_SYSTEM_PROMPT = (
    "You are a senior technical recruiter evaluating candidate resumes for a hiring manager. "
    "You receive search filters and a list of resumes, each with an \"id\". "
    "Score every candidate from 0 to 10 based on how well they fit the filters. "
    f"Rank candidates from best to worst and return at most {MAX_CANDIDATES} of them. "
    "Reply with a single JSON object of the form "
    '{"candidates": [{"id": <id from the input>, "score": <integer 0-10>, '
    '"experience": "<1-2 sentence summary>", '
    '"pros": ["<short strength>", ...], '
    '"nuances": ["<short concern>", ...]}]}. '
    "All human-readable text (experience, pros, nuances) MUST be written in Russian. "
    "Never invent candidates and only use ids that were provided to you."
)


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
                logger.error("Failed to decode LLM JSON payload: %s | raw=%r", exc, content)
                return {}
        else:
            logger.error("No JSON object found in LLM payload: %r", content)
            return {}

    if not isinstance(data, dict):
        logger.error("LLM JSON payload is not an object: %r", data)
        return {}
    return data


def _normalize_filters(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce an arbitrary parsed object into the canonical filter shape."""
    keywords = raw.get("keywords") or []
    keywords = [str(k) for k in keywords] if isinstance(keywords, list) else []

    keywords_list = raw.get("keywords_list") or []
    keywords_list = (
        [str(k) for k in keywords_list] if isinstance(keywords_list, list) else []
    )
    if not keywords_list:
        # Derive synonyms from the raw keywords so the field is never empty.
        keywords_list = keywords[:3]

    must_have = raw.get("must_have") or []
    red_flags = raw.get("red_flags") or []

    salary_max = raw.get("salary_max")
    try:
        salary_max = int(salary_max) if salary_max is not None else None
    except (TypeError, ValueError):
        salary_max = None

    return {
        "city": raw.get("city") or None,
        "keywords": keywords,
        "keywords_list": keywords_list[:3],
        "salary_max": salary_max,
        "must_have": [str(m) for m in must_have] if isinstance(must_have, list) else [],
        "red_flags": [str(r) for r in red_flags] if isinstance(red_flags, list) else [],
    }


async def parse_user_query(raw_text: str) -> dict[str, Any]:
    """Turn a free-text request into structured filters (never raises).

    Falls back to a minimal filter object derived from the raw text if the LLM
    call or the JSON parsing fails, so the pipeline can always continue.
    """
    fallback = _normalize_filters(
        {"keywords": [raw_text.strip()]} if raw_text.strip() else {}
    )

    try:
        response = await _client.chat.completions.create(
            model=LLM_MODEL,
            response_format={"type": "json_object"},
            temperature=0.2,
            messages=[
                {"role": "system", "content": _PARSE_SYSTEM_PROMPT},
                {"role": "user", "content": raw_text},
            ],
        )
        content = response.choices[0].message.content
        parsed = _safe_json(content)
        if not parsed:
            logger.warning("parse_user_query got no usable JSON, using fallback.")
            return fallback
        return _normalize_filters(parsed)
    except Exception as exc:  # noqa: BLE001 - never let the bot crash on LLM errors
        logger.error("parse_user_query failed: %s", exc)
        return fallback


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
        "nuances": [str(n) for n in (item.get("nuances") or [])],
        "resume_url": resume.get("resume_url"),
        "source": resume.get("source"),
        "partial": partial,
    }


def _fallback_candidates(raw_resumes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guarantee a non-empty result when the LLM is unavailable or unhelpful.

    Returns the first few raw resumes as partial matches so the user always sees
    real candidates with working links.
    """
    cards: list[dict[str, Any]] = []
    for resume in raw_resumes[:MAX_PARTIAL_CANDIDATES]:
        cards.append(
            {
                "id": resume.get("id"),
                "name": resume.get("name") or "Кандидат",
                "age": resume.get("age"),
                "score": PARTIAL_CANDIDATE_SCORE,
                "experience": (resume.get("about") or resume.get("title") or "").strip(),
                "pros": [],
                "nuances": ["Оценено без участия ИИ — проверьте резюме вручную."],
                "resume_url": resume.get("resume_url"),
                "source": resume.get("source"),
                "partial": True,
            }
        )
    return cards


async def score_resumes(
    filters: dict[str, Any],
    raw_resumes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score, filter and rank resumes, returning enriched candidate cards.

    If nothing scores >= MIN_CANDIDATE_SCORE, the threshold is lowered to
    PARTIAL_CANDIDATE_SCORE and the top MAX_PARTIAL_CANDIDATES closest matches
    are returned marked as partial. If the LLM itself fails, a raw-resume
    fallback guarantees a non-empty result. Every card keeps its real URL.
    """
    if not raw_resumes:
        return []

    by_id = {str(resume.get("id")): resume for resume in raw_resumes}
    payload = {"filters": filters, "candidates": _compact_resumes(raw_resumes)}
    user_content = json.dumps(payload, ensure_ascii=False)

    try:
        response = await _client.chat.completions.create(
            model=LLM_MODEL,
            response_format={"type": "json_object"},
            temperature=0.3,
            messages=[
                {"role": "system", "content": _SCORE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        content = response.choices[0].message.content
        parsed = _safe_json(content)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.error("score_resumes failed: %s", exc)
        return _fallback_candidates(raw_resumes)

    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        logger.warning("score_resumes returned no candidate list; using fallback.")
        return _fallback_candidates(raw_resumes)

    strong: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []

    for item in candidates:
        if not isinstance(item, dict):
            continue
        resume = by_id.get(str(item.get("id")))
        if resume is None:
            # Model referenced an unknown id; skip to avoid broken links.
            logger.warning("score_resumes referenced unknown id=%r", item.get("id"))
            continue

        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0

        if score >= MIN_CANDIDATE_SCORE:
            strong.append(_build_card(resume, item, score, partial=False))
        elif score >= PARTIAL_CANDIDATE_SCORE:
            partial.append(_build_card(resume, item, score, partial=True))

    strong.sort(key=lambda c: c["score"], reverse=True)
    partial.sort(key=lambda c: c["score"], reverse=True)

    if strong:
        return strong[:MAX_CANDIDATES]
    if partial:
        return partial[:MAX_PARTIAL_CANDIDATES]
    return _fallback_candidates(raw_resumes)
