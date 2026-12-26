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
from parsers import cities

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
    "You are a strict senior recruiter evaluating candidate resumes for a hiring manager. "
    "You receive search filters (including the target role and its synonyms) and a list "
    "of resumes, each with an \"id\". "
    "STRICT RELEVANCE RULE: a candidate whose profession/role is unrelated to the target "
    "role MUST receive score 1 and be excluded, even if they match the city or share "
    "generic words. Never give a partially-related or unrelated profession a score of 5 "
    "or higher (e.g. for a barista role, a call-center operator, driver or accountant "
    "must all get score 1). "
    "For genuinely matching candidates, score 0-10 based on how well they fit the filters. "
    f"Rank matching candidates from best to worst and return at most {MAX_CANDIDATES} of them. "
    "Reply with a single JSON object of the form "
    '{"candidates": [{"id": <id from the input>, "score": <integer 0-10>, '
    '"experience": "<1-2 sentence summary>", '
    '"pros": ["<short strength>", ...], '
    '"nuances": ["<short concern>", ...]}]}. '
    "All human-readable text (experience, pros, nuances) MUST be written in Russian. "
    "Never invent candidates and only use ids that were provided to you."
)

# Appended to every system prompt so the model still returns JSON when the
# provider does not support response_format={"type": "json_object"}.
_JSON_FORMAT_INSTRUCTION = (
    " Always respond with a single valid JSON object and nothing else — "
    "no prose, no explanations and no markdown code fences."
)

# Generic words that carry no role information; excluded from relevance matching
# so that, e.g., "сотрудник кофейни" reduces to the meaningful token "кофейни".
_ROLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "ищу", "ищем", "ищет", "ищут", "поиск", "работа", "работу", "работы",
        "работать", "подработку", "вакансия", "вакансии", "вакансию", "резюме",
        "опыт", "город", "нужен", "нужна", "нужны", "требуется", "сотрудник",
        "сотрудника", "специалист", "специалиста", "человек", "человека",
        "график", "занятость", "полный", "полная", "зарплата", "оклад", "смена",
        "смены", "кандидат", "кандидата", "компания", "фирма", "место", "роль",
    }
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


def _role_tokens(filters: dict[str, Any]) -> list[str]:
    """Return meaningful lowercase role tokens from keywords / synonyms.

    Generic words (see ``_ROLE_STOPWORDS``) and very short tokens are dropped so
    the match is driven by the actual profession, not filler words.
    """
    phrases: list[str] = []
    for phrase in filters.get("keywords_list") or []:
        phrases.append(str(phrase))
    for keyword in filters.get("keywords") or []:
        phrases.append(str(keyword))

    tokens: list[str] = []
    for phrase in phrases:
        normalized = phrase.lower().replace("ё", "е")
        for word in re.findall(r"[a-zа-я0-9-]+", normalized):
            if len(word) < 4 or word in _ROLE_STOPWORDS:
                continue
            if word not in tokens:
                tokens.append(word)
    return tokens


def _root(token: str) -> str:
    """Crude stemming: keep a prefix that survives common Russian endings."""
    return token[:5] if len(token) > 5 else token


def _resume_haystack(resume: dict[str, Any]) -> str:
    """Join the fields that describe a candidate's profession into one string."""
    parts: list[Any] = [resume.get("title"), resume.get("about"), resume.get("name")]
    skills = resume.get("skills")
    if isinstance(skills, list):
        parts.extend(skills)
    elif skills:
        parts.append(skills)
    text = " ".join(str(p) for p in parts if p)
    return text.lower().replace("ё", "е")


def is_role_relevant(filters: dict[str, Any], resume: dict[str, Any]) -> bool:
    """Return True when a resume shares the target role (or a synonym).

    When no meaningful role tokens can be extracted, the candidate is kept so the
    filter never over-restricts a vague query.
    """
    tokens = _role_tokens(filters)
    if not tokens:
        return True

    haystack = _resume_haystack(resume)
    if not haystack:
        return False
    return any(_root(token) in haystack for token in tokens)


def filter_relevant(
    filters: dict[str, Any], raw_resumes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Drop candidates whose title/summary has zero overlap with the target role."""
    relevant = [r for r in raw_resumes if is_role_relevant(filters, r)]
    dropped = len(raw_resumes) - len(relevant)
    if dropped:
        logger.info(
            "Role relevance filter dropped %s/%s unrelated candidates.",
            dropped,
            len(raw_resumes),
        )
    return relevant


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
    call or the JSON parsing fails, so the pipeline can always continue. The city
    is recovered directly from the raw text via a built-in dictionary of Russian
    cities (and their declensions) so a failed/partial parse never degrades to a
    Moscow-only search.
    """
    text_city = cities.extract_city(raw_text)
    fallback_raw: dict[str, Any] = (
        {"keywords": [raw_text.strip()]} if raw_text.strip() else {}
    )
    if text_city:
        fallback_raw["city"] = text_city
    fallback = _normalize_filters(fallback_raw)

    try:
        content = await _chat_json(_PARSE_SYSTEM_PROMPT, raw_text, temperature=0.2)
        parsed = _safe_json(content)
        if not parsed:
            logger.warning("parse_user_query got no usable JSON, using fallback.")
            result = fallback
        else:
            result = _normalize_filters(parsed)
            if not result.get("city") and text_city:
                # LLM omitted the city -> recover it from the request text instead
                # of silently searching only Moscow.
                result["city"] = text_city
    except Exception as exc:  # noqa: BLE001 - never let the bot crash on LLM errors
        logger.error("parse_user_query failed: %s", exc)
        result = fallback

    # Keep the raw request so the source parsers can also recover the city.
    result["raw_text"] = raw_text
    return result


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

    Candidates whose title/summary has zero overlap with the target role are
    discarded up front (strict relevance). If nothing then scores >=
    MIN_CANDIDATE_SCORE, the threshold is lowered to PARTIAL_CANDIDATE_SCORE and
    the top MAX_PARTIAL_CANDIDATES closest matches are returned marked as partial
    — unrelated professions are never included, even here. A raw-resume fallback
    is used only when the LLM itself is unavailable, and it operates on the
    already relevance-filtered list. Every card keeps its real URL.
    """
    if not raw_resumes:
        return []

    relevant = filter_relevant(filters, raw_resumes)
    if not relevant:
        logger.info("No role-relevant candidates to score; returning nothing.")
        return []

    by_id = {str(resume.get("id")): resume for resume in relevant}
    payload = {"filters": filters, "candidates": _compact_resumes(relevant)}
    user_content = json.dumps(payload, ensure_ascii=False)

    try:
        content = await _chat_json(_SCORE_SYSTEM_PROMPT, user_content, temperature=0.3)
        parsed = _safe_json(content)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully
        logger.error("score_resumes failed: %s", exc)
        return _fallback_candidates(relevant)

    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        logger.warning("score_resumes returned no candidate list; using fallback.")
        return _fallback_candidates(relevant)

    if not candidates:
        # The model explicitly found no matching candidates.
        logger.info("Model returned an empty candidate list; nothing to show.")
        return []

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

        # A score of 1 marks an unrelated profession; never surface it.
        if score <= 1:
            continue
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
    # Valid response but nothing relevant enough — show nothing rather than
    # unrelated professions.
    return []
