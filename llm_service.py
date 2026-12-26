"""LLM service.

Wraps an OpenAI-compatible chat completion API (AsyncOpenAI) to:
  * parse a free-text hiring request into structured JSON filters;
  * score and rank raw resumes, keeping only strong candidates.

Both requests use JSON mode and defensive parsing so an unexpected model
response can never crash the bot.
"""

import json
import logging
from typing import Any

from openai import AsyncOpenAI

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    MAX_CANDIDATES,
    MIN_CANDIDATE_SCORE,
)

logger = logging.getLogger(__name__)

_client = AsyncOpenAI(api_key=LLM_API_KEY or "missing", base_url=LLM_BASE_URL)

_PARSE_SYSTEM_PROMPT = (
    "You are a recruitment assistant for a B2B hiring bot. "
    "Extract structured search filters from a hiring manager's free-text request. "
    "Always reply with a single JSON object containing exactly these keys: "
    '"city" (string or null), '
    '"keywords" (array of strings: the role plus key skills), '
    '"salary_max" (integer in RUB or null), '
    '"must_have" (array of strings: mandatory requirements), '
    '"red_flags" (array of strings: things to avoid). '
    "Do not add extra keys and do not add any commentary."
)

_SCORE_SYSTEM_PROMPT = (
    "You are a senior technical recruiter evaluating candidate resumes for a hiring manager. "
    "You receive search filters and a list of resumes, each with an \"id\". "
    f"Score every candidate from 0 to 10 based on how well they fit the filters. "
    f"Keep only candidates with a score of {MIN_CANDIDATE_SCORE} or higher and return at most "
    f"{MAX_CANDIDATES} candidates ranked from best to worst. "
    "Reply with a single JSON object of the form "
    '{"candidates": [{"id": <id from the input>, "score": <integer 0-10>, '
    '"experience": "<1-2 sentence summary>", '
    '"pros": ["<short strength>", ...], '
    '"nuances": ["<short concern>", ...]}]}. '
    "All human-readable text (experience, pros, nuances) MUST be written in Russian. "
    "Never invent candidates and only use ids that were provided to you."
)


def _normalize_filters(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce an arbitrary parsed object into the canonical filter shape."""
    keywords = raw.get("keywords") or []
    must_have = raw.get("must_have") or []
    red_flags = raw.get("red_flags") or []

    salary_max = raw.get("salary_max")
    try:
        salary_max = int(salary_max) if salary_max is not None else None
    except (TypeError, ValueError):
        salary_max = None

    return {
        "city": raw.get("city") or None,
        "keywords": [str(k) for k in keywords] if isinstance(keywords, list) else [],
        "salary_max": salary_max,
        "must_have": [str(m) for m in must_have] if isinstance(must_have, list) else [],
        "red_flags": [str(r) for r in red_flags] if isinstance(red_flags, list) else [],
    }


def _safe_json(content: str | None) -> dict[str, Any]:
    """Parse a JSON string, returning an empty dict on any failure."""
    if not content:
        logger.error("LLM returned empty content.")
        return {}
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.error("Failed to decode LLM JSON payload: %s | raw=%r", exc, content)
        return {}
    if not isinstance(data, dict):
        logger.error("LLM JSON payload is not an object: %r", data)
        return {}
    return data


async def parse_user_query(raw_text: str) -> dict[str, Any]:
    """Turn a free-text request into structured filters.

    Falls back to a minimal filter object derived from the raw text if the LLM
    call or the JSON parsing fails, so the pipeline can always continue.
    """
    fallback = _normalize_filters({"keywords": [raw_text.strip()]} if raw_text.strip() else {})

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


async def score_resumes(
    filters: dict[str, Any],
    raw_resumes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Score, filter and rank resumes, returning enriched candidate cards.

    Each returned candidate keeps its original resume URL so the UI can always
    link back to the real source. Returns an empty list on any failure.
    """
    if not raw_resumes:
        return []

    by_id = {str(resume.get("id")): resume for resume in raw_resumes}
    payload = {
        "filters": filters,
        "candidates": _compact_resumes(raw_resumes),
    }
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
        return []

    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        logger.warning("score_resumes returned no candidate list.")
        return []

    result: list[dict[str, Any]] = []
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
        if score < MIN_CANDIDATE_SCORE:
            continue

        result.append(
            {
                "id": resume.get("id"),
                "name": item.get("name") or resume.get("name") or "Кандидат",
                "age": item.get("age") or resume.get("age"),
                "score": score,
                "experience": (item.get("experience") or "").strip(),
                "pros": [str(p) for p in (item.get("pros") or [])],
                "nuances": [str(n) for n in (item.get("nuances") or [])],
                "resume_url": resume.get("resume_url"),
                "source": resume.get("source"),
            }
        )

    result.sort(key=lambda c: c["score"], reverse=True)
    return result[:MAX_CANDIDATES]
