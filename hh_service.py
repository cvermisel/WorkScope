"""hh.ru service.

Searches resumes through the public hh.ru API and falls back to a set of
realistic mock resumes when no access token is configured or the API rejects
the request. The mock fallback lets the full pipeline (LLM scoring + UI) be
tested end-to-end without credentials.
"""

import logging
from typing import Any, Optional

import aiohttp

from config import HH_ACCESS_TOKEN, MAX_RAW_RESUMES

logger = logging.getLogger(__name__)

HH_API_URL = "https://api.hh.ru/resumes"
# hh.ru requires a descriptive User-Agent for every request.
USER_AGENT = "WorkScope/1.0 (B2B recruitment bot)"
REQUEST_TIMEOUT = 15


async def search_resumes(
    filters: dict[str, Any], limit: int = MAX_RAW_RESUMES
) -> list[dict[str, Any]]:
    """Return a list of raw resumes matching the given filters.

    Tries the live hh.ru API first (when a token is configured) and silently
    falls back to mock data on any error, missing token, or non-2xx status.
    """
    if HH_ACCESS_TOKEN:
        try:
            resumes = await _fetch_from_hh(filters, limit)
            if resumes:
                return resumes
            logger.info("hh.ru returned no resumes; using mock fallback.")
        except Exception as exc:  # noqa: BLE001 - fallback is intentional
            logger.warning("hh.ru request failed (%s); using mock fallback.", exc)
    else:
        logger.info("HH_ACCESS_TOKEN is not set; using mock resumes.")

    return _mock_resumes(filters, limit)


async def _fetch_from_hh(
    filters: dict[str, Any], limit: int
) -> list[dict[str, Any]]:
    """Query the live hh.ru resumes endpoint, raising on non-2xx responses."""
    headers = {
        "User-Agent": USER_AGENT,
        "Authorization": f"Bearer {HH_ACCESS_TOKEN}",
    }
    params: dict[str, Any] = {"per_page": limit}
    keywords = filters.get("keywords") or []
    if keywords:
        params["text"] = " ".join(str(k) for k in keywords)

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(HH_API_URL, headers=headers, params=params) as resp:
            if resp.status in (401, 403):
                raise PermissionError(f"hh.ru access denied (HTTP {resp.status})")
            if resp.status == 429:
                raise RuntimeError("hh.ru rate limit reached (HTTP 429)")
            if resp.status >= 400:
                raise RuntimeError(f"hh.ru returned HTTP {resp.status}")
            data = await resp.json()

    return [_map_hh_resume(item) for item in data.get("items", [])][:limit]


def _map_hh_resume(item: dict[str, Any]) -> dict[str, Any]:
    """Map a raw hh.ru resume object into our internal resume shape."""
    area = item.get("area") or {}
    salary = item.get("salary") or {}
    skills = item.get("skills") or []

    return {
        "id": str(item.get("id", "")),
        "name": _format_name(item.get("first_name"), item.get("last_name")),
        "age": item.get("age"),
        "title": item.get("title") or "Без названия",
        "city": area.get("name"),
        "salary": salary.get("amount"),
        "experience_years": item.get("total_experience", {}).get("months"),
        "skills": [s.get("name") for s in skills if isinstance(s, dict)],
        "about": item.get("title") or "",
        "resume_url": item.get("alternate_url") or f"https://hh.ru/resume/{item.get('id', '')}",
    }


def _format_name(first: Optional[str], last: Optional[str]) -> str:
    """Combine first/last name parts into a readable full name."""
    parts = [p for p in (first, last) if p]
    return " ".join(parts).strip() or "Без имени"


def _salary(base: Optional[int], factor: float) -> Optional[int]:
    """Scale a base salary, returning None when there is no base."""
    if base:
        return int(base * factor)
    return None


def _mock_resumes(
    filters: Optional[dict[str, Any]], limit: int = MAX_RAW_RESUMES
) -> list[dict[str, Any]]:
    """Build a diverse mock resume pool tailored to the parsed filters.

    The mix deliberately contains strong, borderline, and weak candidates so
    the LLM scoring step has something meaningful to filter and rank.
    """
    filters = filters or {}
    city = filters.get("city") or "Москва"
    keywords = [str(k) for k in (filters.get("keywords") or [])] or ["менеджер"]
    primary_kw = keywords[0]
    extra_skills = keywords[1:4]
    salary_max = filters.get("salary_max")
    base = int(salary_max) if isinstance(salary_max, int) else None

    def skills(*extra: str) -> list[str]:
        merged: list[str] = [primary_kw, *extra_skills]
        merged.extend(extra)
        return list(dict.fromkeys(merged))

    resumes: list[dict[str, Any]] = [
        {
            "id": "mock-1",
            "name": "Алексей Смирнов",
            "age": 33,
            "title": f"Senior {primary_kw}",
            "city": city,
            "salary": _salary(base, 0.9),
            "experience_years": 8,
            "skills": skills("Управление командой", "KPI", "OKR"),
            "about": (
                f"8 лет в роли {primary_kw}, выстроил процессы с нуля и управлял "
                f"командой из 12 человек. Подтверждённые метрики роста, стабильные "
                f"результаты на трёх последних местах."
            ),
            "resume_url": "https://hh.ru/resume/mock-1",
        },
        {
            "id": "mock-2",
            "name": "Мария Ковалёва",
            "age": 29,
            "title": f"Ведущий {primary_kw}",
            "city": city,
            "salary": _salary(base, 0.8),
            "experience_years": 6,
            "skills": skills("Аналитика", "Отчётность"),
            "about": (
                f"6 лет опыта как {primary_kw}, сильные коммуникации и работа с "
                f"заказчиком. Есть портфолио успешных проектов и рекомендации "
                f"от предыдущих руководителей."
            ),
            "resume_url": "https://hh.ru/resume/mock-2",
        },
        {
            "id": "mock-3",
            "name": "Дмитрий Орлов",
            "age": 38,
            "title": f"{primary_kw} (удалённо)",
            "city": city,
            "salary": _salary(base, 1.35),
            "experience_years": 12,
            "skills": skills("Стратегия", "Бюджетирование"),
            "about": (
                f"12 лет опыта, очень сильный по навыкам {primary_kw}, но ожидания "
                f"по зарплате существенно выше указанного бюджета. Рассматривает "
                f"только полностью удалённый формат."
            ),
            "resume_url": "https://hh.ru/resume/mock-3",
        },
        {
            "id": "mock-4",
            "name": "Екатерина Volkova",
            "age": 27,
            "title": primary_kw,
            "city": "Санкт-Петербург",
            "salary": _salary(base, 0.7),
            "experience_years": 4,
            "skills": skills("CRM", "Excel"),
            "about": (
                f"4 года как {primary_kw}, хорошие базовые навыки, но готова "
                f"переехать только через полгода. Сейчас проживает в другом городе."
            ),
            "resume_url": "https://hh.ru/resume/mock-4",
        },
        {
            "id": "mock-5",
            "name": "Иван Петрук",
            "age": 24,
            "title": f"Junior {primary_kw}",
            "city": city,
            "salary": _salary(base, 0.5),
            "experience_years": 1,
            "skills": skills("Теория", "Курсы"),
            "about": (
                f"Начинающий специалист, всего 1 год опыта, преимущественно "
                f"на учебных проектах. По ключевым требованиям опыта пока "
                f"недостаточно."
            ),
            "resume_url": "https://hh.ru/resume/mock-5",
        },
        {
            "id": "mock-6",
            "name": "Сергей Морозов",
            "age": 31,
            "title": f"{primary_kw} / фриланс",
            "city": city,
            "salary": _salary(base, 0.85),
            "experience_years": 7,
            "skills": skills("Быстрый найм", "Разные проекты"),
            "about": (
                f"7 лет опыта, но за последние 3 года сменил 6 компаний со сроками "
                f"по 4-5 месяцев. Частая смена мест работы — потенциальный риск."
            ),
            "resume_url": "https://hh.ru/resume/mock-6",
        },
        {
            "id": "mock-7",
            "name": "Ольга Зайцева",
            "age": 35,
            "title": "Бухгалтер / офис-менеджер",
            "city": city,
            "salary": _salary(base, 0.6),
            "experience_years": 10,
            "skills": ["1С", "Кадровый учёт", "Делопроизводство"],
            "about": (
                "10 лет опыта, но в смежной области (бухгалтерия и администрирование). "
                "Профильных навыков по запросу нет."
            ),
            "resume_url": "https://hh.ru/resume/mock-7",
        },
        {
            "id": "mock-8",
            "name": "Артём Соколов",
            "age": 30,
            "title": f"{primary_kw} (проектно)",
            "city": city,
            "salary": _salary(base, 0.75),
            "experience_years": 5,
            "skills": skills("Презентации", "Наставничество"),
            "about": (
                f"5 лет опыта как {primary_kw}, сильные профильные навыки, но готов "
                f"брать только проекты на 3 месяца. Долгосрочное сотрудничество "
                f"под вопросом."
            ),
            "resume_url": "https://hh.ru/resume/mock-8",
        },
    ]
    return resumes[:limit]
