"""Regression tests for the low-yield fix across all 5 job boards.

Covers:
  1. ``search_api_parser``: Serper depth ``num=25``, plain-language queries and
     ``_is_relevant()`` keeping genuine Avito/SuperJob/Rabota/Zarplata resume
     pages whose URL path lacks ``/resume/`` (text evidence decides, employer
     job ads are rejected).
  2. ``aggregator``: candidates from the four HTML-blocked boards survive a
     FAILED profile fetch via their Google title + snippet (>= 35 chars), while
     inactive ("не ищет работу") and stale-year (2010-2024) stubs stay dropped.
  3. ``hh_parser``: every direct HH request passes ``text={role}`` and sorts by
     the freshest publication date (``order_by="publication_time"``).
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest

from parsers import aggregator, hh_parser, search_api_parser

CURRENT_YEAR = datetime.now(timezone.utc).year


# ---------------------------------------------------------------------------
# 1. Serper depth + plain-language queries
# ---------------------------------------------------------------------------

def test_serper_num_is_25():
    assert search_api_parser.SERPER_NUM == 25


def test_queries_are_plain_language_and_deep():
    queries = search_api_parser.build_queries(
        {"city": "Красноярск", "keywords": ["сварщик"]}
    )
    assert [num for _q, num in queries] == [25, 25, 25]
    texts = [q for q, _num in queries]
    assert texts[0] == "сварщик Красноярск резюме hh"
    assert texts[1] == "сварщик Красноярск резюме авито"
    assert texts[2] == "сварщик Красноярск резюме superjob работа зарплата"
    # No quotes, no minus signs, no site: anywhere; no tbs field in the request.
    for text in texts:
        assert '"' not in text and "-" not in text and "site:" not in text
    source = (
        Path(search_api_parser.__file__).read_text(encoding="utf-8")
    )
    assert '"tbs"' not in source


# ---------------------------------------------------------------------------
# 2. _is_relevant keeps non-/resume/ paths on the four blocked boards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "url,title,snippet",
    [
        # Avito profile under /predlozheniya_uslug/ — no /resume/ anywhere.
        (
            "https://www.avito.ru/krasnoyarsk/predlozheniya_uslug/"
            "svarka_metalla_123456789",
            "Сварщик, резюме — Авито Красноярск",
            "Ищу работу сварщиком, опыт 7 лет, 5 разряд",
        ),
        # Avito category path with 'резюме' only in the Google title.
        (
            "https://krasnoyarsk.avito.ru/professionalnye_uslugi",
            "Резюме электрика в Красноярске",
            None,
        ),
        # SuperJob resume without a /resume/ path segment.
        (
            "https://krasnoyarsk.superjob.ru/rezume-catalog/scheduler-999.html",
            "Диспетчер — резюме кандидата",
            "Опыт работы 4 года, ищу работу в Красноярске",
        ),
        # Rabota.ru profile page.
        (
            "https://www.rabota.ru/baza_rezyume/account_55555.html",
            "Резюме бухгалтера, Красноярск",
            "Ищу работу, опыт 10 лет в 1С",
        ),
        # Zarplata.ru profile page.
        (
            "https://krasnoyarsk.zarplata.ru/rezume/kandidat-777",
            "Кладовщик — резюме",
            "Опыт складской работы 3 года",
        ),
    ],
)
def test_is_relevant_keeps_genuine_non_hh_resumes(url, title, snippet):
    assert "/resume/" not in url.lower()
    assert search_api_parser._is_relevant(url, title, snippet) is True


def test_is_relevant_drops_employer_ads_on_blocked_boards():
    # Employer vacancy phrasing wins over an incidental 'резюме' mention.
    assert (
        search_api_parser._is_relevant(
            "https://www.avito.ru/krasnoyarsk/trebuetsya-svarshik_987654321",
            "Требуется сварщик на вахту",
            "Резюме соискателей не рассматриваются, звоните",
        )
        is False
    )
    assert (
        search_api_parser._is_relevant(
            "https://krasnoyarsk.superjob.ru/vacancy/12345",
            "Вакансия компании ООО Ромашка — менеджер",
            "требуется сотрудник",
        )
        is False
    )


def test_is_relevant_needs_resume_evidence_on_blocked_boards():
    # No candidate marker at all -> not a resume page.
    assert (
        search_api_parser._is_relevant(
            "https://www.avito.ru/krasnoyarsk/kupit-mobil",
            "Купить автомобиль в Красноярске",
            "Объявление о продаже авто с пробегом",
        )
        is False
    )


def test_is_relevant_still_filters_hh_paths_and_foreign_hosts():
    assert search_api_parser._is_relevant("https://ekb.hh.ru/resume/123456") is True
    assert (
        search_api_parser._is_relevant("https://chelyabinsk.hh.ru/resumes/buhgalter")
        is False
    )
    assert (
        search_api_parser._is_relevant("https://ekb.hh.ru/vacancy/99999999") is False
    )
    assert search_api_parser._is_relevant("https://not-hh.ru/resume/1") is False


# ---------------------------------------------------------------------------
# 3. Failed HTML enrichment preserves blocked-board Google snippets
# ---------------------------------------------------------------------------

def _stub(url, title, about):
    return {
        "id": aggregator.common.make_id(url),
        "name": "Кандидат",
        "title": title,
        "about": about,
        "resume_url": url,
        "source": aggregator.common.source_badge(url),
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://www.avito.ru/krasnoyarsk/predlozheniya_uslug/svarka_123456789",
        "https://krasnoyarsk.superjob.ru/rezume/kandidat-999",
        "https://www.rabota.ru/baza_rezyume/account-55555",
        "https://krasnoyarsk.zarplata.ru/rezume/kandidat-777",
    ],
)
def test_blocked_board_stub_survives_failed_enrichment(url):
    item = _stub(
        url,
        "Сварщик, резюме — поиск работы",
        f"Опыт 6 лет, 5 разряд, готов к командировкам, обновлено {CURRENT_YEAR}",
    )
    assert aggregator._stub_survives_failed_enrichment(item) is True


def test_blocked_board_short_snippet_is_dropped():
    item = _stub(
        "https://www.avito.ru/krasnoyarsk/predlozheniya_uslug/x_1",
        "Сварщик",
        "коротко",  # < 35 chars combined
    )
    assert aggregator._stub_survives_failed_enrichment(item) is False


def test_inactive_blocked_board_stub_is_dropped():
    item = _stub(
        "https://www.avito.ru/krasnoyarsk/predlozheniya_uslug/y_2",
        "Резюме: слесарь",
        "Не ищет работу, сменил профессию, опыт 12 лет в авиации ранее",
    )
    assert aggregator._stub_survives_failed_enrichment(item) is False


def test_stale_year_blocked_board_stub_is_dropped():
    item = _stub(
        "https://krasnoyarsk.superjob.ru/rezume/zombi-1",
        "Резюме: оператор",
        "Опыт работы на станках, обновлено 19.08.2016",
    )
    assert aggregator._stub_survives_failed_enrichment(item) is False


def test_work_history_years_do_not_count_as_stale():
    # A normal experience range 2018-2024 must NOT drop a fresh candidate.
    item = _stub(
        "https://krasnoyarsk.zarplata.ru/rezume/fresh-1",
        "Резюме: токарь",
        "Опыт работы 2018-2024 на заводе, ищу работу, разряд 5",
    )
    assert aggregator._stub_survives_failed_enrichment(item) is True


def test_hh_stub_keeps_stricter_detail_bar():
    thin = _stub(
        "https://ekb.hh.ru/resume/aaa111",
        "Резюме: менеджер",
        "опыт продаж в рознице",  # ~40 chars < MIN_ENRICHED_CHARS (80)
    )
    assert aggregator._candidate_detail_chars(thin) < aggregator.MIN_ENRICHED_CHARS
    assert aggregator._stub_survives_failed_enrichment(thin) is False

    rich = _stub(
        "https://ekb.hh.ru/resume/bbb222",
        "Резюме: менеджер по продажам",
        "Опыт активных продаж B2B 8 лет, CRM amoCRM, управление отделом из 5 человек",
    )
    assert aggregator._stub_survives_failed_enrichment(rich) is True


def test_listing_urls_never_survive_failed_enrichment():
    listing = _stub(
        "https://www.avito.ru/krasnoyarsk/rezume?q=svarshik",
        "Резюме сварщика — подборка объявлений на Авито Красноярск",
        "сотни актуальных анкет кандидатов ищущих работу рядом с вами ежедневно",
    )
    assert aggregator.is_listing_url(listing["resume_url"]) is True
    assert aggregator._stub_survives_failed_enrichment(listing) is False


def test_resolve_profiles_keeps_avito_candidate_when_fetch_fails(monkeypatch):
    """End-to-end: a blocked Avito profile reaches llm_service scoring."""

    async def dead_fetch(session, url):
        return None  # simulate HTTP 403 / "профиль недоступен"

    monkeypatch.setattr(aggregator, "_fetch_page_html", dead_fetch)
    avito = _stub(
        "https://www.avito.ru/krasnoyarsk/predlozheniya_uslug/svarka_555",
        "Резюме: сварщик 5 разряда",
        "Ищу работу в Красноярске, опыт 7 лет, сварка металлоконструкций",
    )
    resolved = asyncio.run(
        aggregator.resolve_profiles([avito], {"city": "Красноярск"})
    )
    assert len(resolved) == 1
    assert resolved[0]["resume_url"] == avito["resume_url"]
    # Google snippet preserved verbatim for llm_service to score.
    assert resolved[0]["about"] == avito["about"]


# ---------------------------------------------------------------------------
# 4. Direct HH fallback sorted by freshness + targeted at the role
# ---------------------------------------------------------------------------

class _Recorder:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def fetch_json(self, session, url, params=None, headers=None, **kwargs):
        self.calls.append({"url": url, "params": dict(params or {})})
        return self.response

    async def fetch_html(self, session, url, params=None, headers=None, **kwargs):
        self.calls.append({"url": url, "params": dict(params or {})})
        return "<html><body>заблокировано</body></html>"


@pytest.fixture()
def recorded_hh(monkeypatch):
    recorder = _Recorder({"items": []})
    monkeypatch.setattr(hh_parser.common, "fetch_json", recorder.fetch_json)
    monkeypatch.setattr(hh_parser.common, "fetch_html", recorder.fetch_html)

    # Skip city resolution network calls.
    async def no_area(session, city):
        return None

    monkeypatch.setattr(hh_parser, "_resolve_area", no_area)
    return recorder


def test_hh_api_requests_target_role_and_sort_by_publication_time(recorded_hh):
    filters = {"city": "Красноярск", "keywords": ["сварщик"], "keywords_list": []}
    asyncio.run(hh_parser.search_resumes(filters, limit=10))
    api_calls = [c for c in recorded_hh.calls if "api.hh.ru" in c["url"]]
    web_calls = [c for c in recorded_hh.calls if "api.hh.ru" not in c["url"]]
    assert api_calls and web_calls
    for call in api_calls + web_calls:
        assert call["params"].get("text") == "сварщик"
        assert call["params"].get("order_by") == "publication_time"


def test_hh_synonym_phrase_still_carries_role_and_order(recorded_hh):
    filters = {
        "city": "Иркутск",
        "keywords": ["программист"],
        "keywords_list": ["python разработчик"],
    }
    asyncio.run(hh_parser.search_resumes(filters, limit=10))
    api_calls = [c for c in recorded_hh.calls if "api.hh.ru" in c["url"]]
    assert api_calls
    assert api_calls[0]["params"]["text"] == "python разработчик"
    assert api_calls[0]["params"]["order_by"] == "publication_time"


def test_hh_order_by_constant():
    assert hh_parser.ORDER_BY_FRESH == "publication_time"
