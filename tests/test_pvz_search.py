"""Tests for the strictly scoped PVZ search enhancement.

Covers:
  1. ``is_pvz_role`` case-insensitive detection (ПВЗ, WB/Wildberries, Ozon/Озон,
     Яндекс Маркет) and non-PVZ roles returning False.
  2. Plain-text PVZ queries ONLY (no OR/parentheses/quotes/site:/-inurl:): 4 exact
     resume-first Serper templates and 4 clean HH phrases with ``text.logic=any``
     + separate calls, Serper HTTP 400 key rotation + fallback, and relaxed PVZ
     pre-filter keeping retail/PVZ resume hits while non-PVZ stays unchanged.
  3. Relaxed title-only matching for PVZ roles:
     - HH direct requests search name+description instead of only ``name``;
     - PVZ snippet/body mentions (incl. "Продавец-кассир", "Администратор",
       "Менеджер по работе с клиентами") survive failed HTML enrichment;
     - LLM scoring receives PVZ snippet/body matching instructions and accepts
       such candidates, while non-PVZ prompts are unchanged.
  4. Strict catalog/unique-ID/vacancy URL guards stay intact for PVZ searches.
  5. 1400-char profile/summary cap, cross-board person deduplication
     (name + city + age/salary), suburb geo acceptance vs distant "готов к переезду"
     rejection, budget +15% and overqualified guards, and anti-garbage rules
     (vacancies, catalogs, inactive, stale <2024, 2-word filler, under 18).

Runs with ``unittest`` (or pytest). Missing third-party packages (bs4, aiohttp,
openai, dotenv) are stubbed in ``sys.modules`` only when not installed locally.
"""

import asyncio
import json
import os
import sys
import types
import unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("BOT_TOKEN", "123456:test-token")
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")


def _ensure_module_stubs() -> None:
    try:
        import dotenv  # noqa: F401
    except ImportError:
        m = types.ModuleType("dotenv")
        m.load_dotenv = lambda *a, **k: False
        sys.modules["dotenv"] = m

    try:
        import aiohttp  # noqa: F401
    except ImportError:
        m = types.ModuleType("aiohttp")

        class _ClientError(Exception):
            pass

        class _ClientTimeout:
            def __init__(self, total=None):
                self.total = total

        class _ClientSession:
            def __init__(self, *a, **k):
                pass

        m.ClientError = _ClientError
        m.ClientTimeout = _ClientTimeout
        m.ClientSession = _ClientSession
        sys.modules["aiohttp"] = m

    try:
        import bs4  # noqa: F401
    except ImportError:
        m = types.ModuleType("bs4")

        class BeautifulSoup:
            def __init__(self, *a, **k):
                pass

            def select(self, *a, **k):
                return []

        m.BeautifulSoup = BeautifulSoup
        sys.modules["bs4"] = m

    try:
        import openai  # noqa: F401
    except ImportError:
        m = types.ModuleType("openai")

        class AsyncOpenAI:
            def __init__(self, *a, **k):
                pass

        m.AsyncOpenAI = AsyncOpenAI
        sys.modules["openai"] = m


_ensure_module_stubs()

import aggregator  # noqa: E402
import diagnostics  # noqa: E402
import hh_parser  # noqa: E402
import llm_service  # noqa: E402
import search_api_parser  # noqa: E402
from parsers import common  # noqa: E402


PVZ_REQUIRED_SYNONYMS = (
    "ПВЗ",
    "пункт выдачи",
    "Wildberries",
    "Ozon",
    "оператор выдачи",
    "менеджер по работе с клиентами",
)


class TestIsPvzRole(unittest.TestCase):
    def test_positive_pvZ_keywords_case_insensitive(self):
        positives = [
            "ПВЗ",
            "пвз",
            "Оператор ПВЗ",
            "сотрудник пвз",
            "WB",
            "wb",
            "Менеджер WB",
            "Wildberries",
            "wildberries",
            "Вайлдберриз",
            "Ozon",
            "OZON",
            "Озон",
            "озон",
            "Яндекс Маркет",
            "яндекс маркет",
            "Яндекс.Маркет",
            "Пункт выдачи",
            "пункт выдачи заказов",
            "Оператор выдачи",
        ]
        for role in positives:
            with self.subTest(role=role):
                self.assertTrue(common.is_pvz_role(role))
                self.assertTrue(search_api_parser.is_pvz_role(role))
                self.assertTrue(hh_parser.is_pvz_role(role))
                self.assertTrue(llm_service.is_pvz_role(role))

    def test_negative_non_pvz_roles(self):
        negatives = [
            None,
            "",
            "Автослесарь",
            "Бариста",
            "Бухгалтер",
            "Продавец-кассир",
            "Сварщик",
            "Программист",
            "Кладовщик",
        ]
        for role in negatives:
            with self.subTest(role=role):
                self.assertFalse(common.is_pvz_role(role))


class TestPvzQueryExpansion(unittest.TestCase):
    @staticmethod
    def _expected_plain(city: str) -> list[str]:
        return [
            f"резюме Wildberries Ozon {city} hh",
            f"резюме пункт выдачи {city} авито",
            f"резюме Wildberries Ozon {city} superjob",
            f"резюме продавец администратор {city} городработ",
        ]

    def _assert_clean_plain(self, query: str):
        self.assertNotIn(" OR ", f" {query} ")
        self.assertNotIn("OR", query.split())
        self.assertNotIn("or", query.lower().split())
        for forbidden in ("(", ")", '"', "“", "”", "site:", "-inurl:"):
            self.assertNotIn(forbidden, query)

    def test_serper_queries_plain_text_only_for_pvz(self):
        queries = search_api_parser.build_queries(
            {"city": "Иркутск", "keywords": ["ПВЗ"]}
        )
        self.assertEqual(len(queries), 4)
        self.assertEqual([n for _q, n in queries], [25, 25, 25, 25])
        self.assertEqual([q for q, _n in queries], self._expected_plain("Иркутск"))
        for q, _n in queries:
            self._assert_clean_plain(q)
            self.assertIn("Иркутск", q)
            self.assertIn("резюме", q)

    def test_serper_queries_plain_text_for_wb_and_market_keywords(self):
        for role in ("WB", "Ozon", "Яндекс Маркет", "Wildberries"):
            with self.subTest(role=role):
                qs = [q for q, _n in search_api_parser.build_queries(
                    {"city": "Красноярск", "keywords": [role]}
                )]
                self.assertEqual(qs, self._expected_plain("Красноярск"))
                for q in qs:
                    self._assert_clean_plain(q)

    def test_non_pvz_serper_queries_unchanged(self):
        for role in ("сварщик", "бариста", "автослесарь", "Продавец-кассир"):
            with self.subTest(role=role):
                qs = search_api_parser.build_queries(
                    {"city": "Красноярск", "keywords": [role]}
                )
                expected = [
                    f"{role} Красноярск резюме hh",
                    f"{role} Красноярск резюме авито",
                    f"{role} Красноярск резюме superjob работа зарплата",
                    f"{role} Красноярск резюме городработ карьерист профи",
                ]
                self.assertEqual([q for q, _n in qs], expected)

    def test_common_search_phrases_pvz_vs_non_pvz(self):
        pvz_phrases = common.search_phrases(
            {"city": "Иркутск", "keywords": ["Оператор ПВЗ"]}, limit=2
        )
        self.assertEqual(pvz_phrases, ["оператор ПВЗ", "пункт выдачи"])
        pvz_all4 = common.pvz_search_phrases(
            {"city": "Иркутск", "keywords": ["Оператор ПВЗ ozon"]}, limit=4
        )
        self.assertEqual(
            pvz_all4, ["оператор ПВЗ", "пункт выдачи", "Wildberries", "Ozon"]
        )
        for phrase in pvz_phrases + pvz_all4:
            self._assert_clean_plain(phrase)

        self.assertEqual(
            common.search_phrases(
                {"city": "Иркутск", "keywords": ["сварщик"]}, limit=2
            ),
            ["сварщик"],
        )

    def test_serper_key_rotation_on_http_400_and_ddg_fallback(self):
        tried_keys: list[str] = []

        class _Resp:
            def __init__(self, status, payload):
                self.status = status
                self._payload = payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self):
                import json

                return json.dumps(self._payload)

        class _Session:
            def __init__(self, fail_status=400):
                self.fail_status = fail_status

            def post(self, url, headers=None, json=None):
                key = (headers or {}).get("X-API-KEY")
                tried_keys.append(key)
                if key == "key-1":
                    return _Resp(self.fail_status, {"error": "bad request"})
                return _Resp(200, {"organic": [{"link": "https://hh.ru/resume/12345678"}]})

        orig_keys = search_api_parser.SERPER_API_KEYS
        orig_single = search_api_parser.SERPER_API_KEY
        orig_idx = search_api_parser._SERPER_KEY_INDEX
        search_api_parser.SERPER_API_KEYS = ["key-1", "key-2", "key-3"]
        search_api_parser.SERPER_API_KEY = None
        search_api_parser._SERPER_KEY_INDEX = 0
        try:
            data = asyncio.run(
                search_api_parser._serper_query(
                    _Session(400), "оператор ПВЗ Иркутск резюме hh", 25
                )
            )
            self.assertIn("organic", data)
            self.assertEqual(tried_keys, ["key-1", "key-2"])

            # When ALL keys answer 400, _serper_query raises and search_resumes
            # falls back to public search (DuckDuckGo).
            tried_keys.clear()
            search_api_parser._SERPER_KEY_INDEX = 0

            class _AllFailSession(_Session):
                def post(self, url, headers=None, json=None):
                    key = (headers or {}).get("X-API-KEY")
                    tried_keys.append(key)
                    return _Resp(400, {"error": "bad request"})

            with self.assertRaises(RuntimeError):
                asyncio.run(
                    search_api_parser._serper_query(
                        _AllFailSession(), "администратор ПВЗ Иркутск резюме hh", 25
                    )
                )
            self.assertEqual(tried_keys, ["key-1", "key-2", "key-3"])

            async def fake_serper_search(filters, limit):
                return []

            fallback_marker = [{"id": "ddg-1", "title": "Оператор ПВЗ"}]
            orig_ddg = search_api_parser._public_search
            orig_serper = search_api_parser._serper_search

            async def fake_public(filters, limit):
                return fallback_marker

            search_api_parser._serper_search = fake_serper_search
            search_api_parser._public_search = fake_public
            try:
                out = asyncio.run(
                    search_api_parser.search_resumes(
                        {"city": "Иркутск", "keywords": ["ПВЗ"]}, limit=10
                    )
                )
                self.assertEqual(out, fallback_marker)
            finally:
                search_api_parser._public_search = orig_ddg
                search_api_parser._serper_search = orig_serper
        finally:
            search_api_parser.SERPER_API_KEYS = orig_keys
            search_api_parser.SERPER_API_KEY = orig_single
            search_api_parser._SERPER_KEY_INDEX = orig_idx


class TestHhTitleOnlyRelaxation(unittest.TestCase):
    def test_hh_search_field_relaxed_only_for_pvz(self):
        calls = []

        async def fake_fetch_json(session, url, params=None, headers=None, **kw):
            calls.append(("api", dict(params or {})))
            return {"items": []}

        async def fake_fetch_html(session, url, params=None, headers=None, **kw):
            calls.append(("web", dict(params or {})))
            return "<html><body></body></html>"

        class _Session:
            async def close(self):
                pass

        orig_json = common.fetch_json
        orig_html = common.fetch_html
        orig_session = common.new_session
        orig_resolve = hh_parser._resolve_area
        common.fetch_json = fake_fetch_json
        common.fetch_html = fake_fetch_html
        common.new_session = lambda: _Session()

        async def fake_resolve(session, city):
            return 64

        hh_parser._resolve_area = fake_resolve
        try:
            asyncio.run(
                hh_parser.search_resumes(
                    {"city": "Иркутск", "keywords": ["сварщик"], "keywords_list": ["сварщик"]},
                    limit=10,
                )
            )
            non_pvz_calls = list(calls)
            calls.clear()

            asyncio.run(
                hh_parser.search_resumes(
                    {"city": "Иркутск", "keywords": ["ПВЗ"], "keywords_list": ["ПВЗ"]},
                    limit=10,
                )
            )
            pvz_calls = list(calls)
        finally:
            common.fetch_json = orig_json
            common.fetch_html = orig_html
            common.new_session = orig_session
            hh_parser._resolve_area = orig_resolve

        self.assertTrue(non_pvz_calls)
        self.assertTrue(pvz_calls)
        for kind, params in non_pvz_calls:
            self.assertEqual(params.get("search_field"), "name")
            self.assertNotIn("text.field", params)
            self.assertEqual(params.get("order_by"), "publication_time")
        expected_phrases = {"оператор ПВЗ", "пункт выдачи", "Wildberries", "Ozon"}
        for kind, params in pvz_calls:
            self.assertEqual(params.get("order_by"), "publication_time")
            self.assertEqual(params.get("area"), 64)
            self.assertTrue(params.get("text"))
            self.assertIn(params["text"], expected_phrases)
            for forbidden in ("OR", "(", ")", '"', "site:", "-inurl:"):
                self.assertNotIn(forbidden, params["text"])
            if kind == "api":
                # Official HH API triad: everywhere + OR logic so multi-word
                # phrases never return 0 in regional cities like Irkutsk.
                self.assertEqual(params.get("text.field"), "everywhere")
                self.assertEqual(params.get("text.logic"), "any")
                self.assertEqual(params.get("text.period"), "all_time")
            else:
                sf = params.get("search_field")
                self.assertNotEqual(sf, "name")
                self.assertIn("name", sf)
                self.assertIn("description", sf)
                self.assertEqual(params.get("logic"), "any")
        api_texts = {p.get("text") for k, p in pvz_calls if k == "api"}
        self.assertEqual(api_texts, expected_phrases)
        web_texts = {p.get("text") for k, p in pvz_calls if k == "web"}
        self.assertEqual(web_texts, expected_phrases)

    def test_hh_web_parser_keeps_pvz_snippet_only_for_pvz(self):
        class _Node:
            def __init__(self, href=None, text="", parent=None):
                self._href = href
                self._text = text
                self._parent = parent

            def get(self, key, default=None):
                if key == "href":
                    return self._href
                return default

            def get_text(self, sep=" "):
                return self._text

            def find_parent(self, tag=None, attrs=None, **kw):
                return self._parent

        class _Card:
            def get_text(self, sep=" "):
                return "Продавец-кассир 2 года работы в ПВЗ Ozon, выдача заказов"

        class _Soup:
            def __init__(self, *a, **k):
                pass

            def select(self, sel):
                parent = _Card()
                return [
                    _Node(
                        href="https://hh.ru/resume/1234567890123456",
                        text="Продавец-кассир",
                        parent=parent,
                    )
                ]

        orig_bs = hh_parser.BeautifulSoup
        hh_parser.BeautifulSoup = _Soup
        try:
            pvz_items = hh_parser._parse_web_html(
                "<html></html>",
                {"city": "Иркутск", "keywords": ["ПВЗ"]},
                10,
            )
            non_pvz_items = hh_parser._parse_web_html(
                "<html></html>",
                {"city": "Иркутск", "keywords": ["Бариста"]},
                10,
            )
        finally:
            hh_parser.BeautifulSoup = orig_bs

        self.assertEqual(len(pvz_items), 1)
        self.assertIn("ПВЗ Ozon", pvz_items[0]["about"] or "")
        self.assertEqual(len(non_pvz_items), 1)
        self.assertIsNone(non_pvz_items[0]["about"])


class TestPvzSnippetMatching(unittest.TestCase):
    def test_relaxed_titles_with_pvz_body_mentions(self):
        cases = [
            ("Продавец-кассир", "2 года в ПВЗ Ozon, выдача заказов и приём товара"),
            ("Администратор", "Работа в пункте выдачи Wildberries, учёт товара"),
            ("Менеджер по работе с клиентами", "Обслуживание клиентов в ПВЗ WB"),
            ("Продавец-кассир", "Кассир в пункте выдачи Яндекс Маркет"),
        ]
        for title, body in cases:
            with self.subTest(title=title):
                self.assertTrue(common.is_pvz_profile_match(title, body))

    def test_non_pvz_body_without_pvz_mention_not_matched(self):
        self.assertFalse(
            common.is_pvz_profile_match("Продавец-кассир", "Работа в супермаркете у кассы")
        )
        self.assertFalse(common.is_pvz_profile_match("Сварщик", "Варил трубы 5 лет"))

    def test_stub_survival_relaxed_for_pvz_only(self):
        # ~50 chars title+about: passes PVZ relaxed bar (>=20 w/ PVZ mention),
        # fails non-PVZ HH bar (>=80 chars).
        item = {
            "title": "Продавец-кассир",
            "about": "Опыт работы в ПВЗ Ozon, выдача заказов",
            "resume_url": "https://hh.ru/resume/1234567890123456",
        }
        self.assertTrue(
            aggregator._stub_survives_failed_enrichment(
                item, {"keywords": ["ПВЗ"]}
            )
        )
        self.assertFalse(
            aggregator._stub_survives_failed_enrichment(
                item, {"keywords": ["Бариста"]}
            )
        )
        self.assertFalse(aggregator._stub_survives_failed_enrichment(item))

        admin_item = {
            "title": "Администратор",
            "about": "Пункт выдачи WB",
            "resume_url": "https://hh.ru/resume/2234567890123456",
        }
        self.assertTrue(
            aggregator._stub_survives_failed_enrichment(
                admin_item, {"keywords": ["Wildberries"]}
            )
        )

        # Strict bans still apply for PVZ: inactive and listing URLs dropped.
        inactive = {**item, "about": "ПВЗ Ozon, не ищет работу сейчас"}
        self.assertFalse(
            aggregator._stub_survives_failed_enrichment(
                inactive, {"keywords": ["ПВЗ"]}
            )
        )
        listing = {**item, "resume_url": "https://hh.ru/resumes/..."}
        listing["resume_url"] = "https://hh.ru/search/resume?text=%D0%BF%D0%B2%D0%B7"
        self.assertFalse(
            aggregator._stub_survives_failed_enrichment(
                listing, {"keywords": ["ПВЗ"]}
            )
        )


class TestPvzLlmScoringAndGuards(unittest.TestCase):
    def test_llm_prompt_and_candidate_acceptance_pvZ(self):
        captured = {}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            captured["system"] = system_prompt
            captured["user"] = user_content
            return (
                '{"candidates": [{"id": "p1", "score": 8, '
                '"experience": "2 года в ПВЗ Ozon", "age": 29, '
                '"pros": ["2 года опыта в ПВЗ"], "risks": [], '
                '"question": "Готовы к сменному графику?"}]}'
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        resume = {
            "id": "p1",
            "name": "Ольга",
            "title": "Продавец-кассир",
            "city": "Иркутск",
            "about": "Опыт работы в ПВЗ Ozon 2 года, выдача заказов, Иркутск",
            "resume_url": "https://hh.ru/resume/abcdef1234567890",
            "source": "HH.ru",
        }
        try:
            pvz_res = asyncio.run(
                llm_service.score_resumes(
                    {"city": "Иркутск", "keywords": ["ПВЗ"]}, [dict(resume)]
                )
            )
            self.assertIn("Продавец-кассир", captured["system"])
            self.assertIn("Администратор", captured["system"])
            self.assertIn("Менеджер по работе с клиентами", captured["system"])
            self.assertIn("PVZ ROLE MATCHING RULE", captured["system"])
            self.assertEqual(len(pvz_res), 1)
            self.assertEqual(pvz_res[0]["score"], 8)

            # Non-PVZ prompt stays byte-identical to the original constant.
            asyncio.run(
                llm_service.score_resumes(
                    {"city": "Иркутск", "keywords": ["Бариста"]}, [dict(resume)]
                )
            )
            self.assertEqual(captured["system"], llm_service._SCORE_SYSTEM_PROMPT)
            self.assertNotIn("PVZ ROLE MATCHING RULE", captured["system"])
        finally:
            llm_service._chat_json = orig_chat

    def test_pvZ_overqualified_still_filtered(self):
        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            return (
                '{"candidates": [{"id": "boss", "score": 9, '
                '"experience": "Руководство ПВЗ", "pros": [], "risks": [], '
                '"question": "Почему ушли?"}]}'
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        resume = {
            "id": "boss",
            "name": "Игорь",
            "title": "Руководитель отдела выдачи / Управляющий ПВЗ",
            "city": "Иркутск",
            "about": "Руководитель сети ПВЗ, Иркутск",
            "resume_url": "https://hh.ru/resume/bbcdef1234567890",
            "source": "HH.ru",
        }
        try:
            res = asyncio.run(
                llm_service.score_resumes(
                    {"city": "Иркутск", "keywords": ["ПВЗ"]}, [resume]
                )
            )
            self.assertEqual(res, [])
        finally:
            llm_service._chat_json = orig_chat

    def test_catalog_and_unique_id_guards_unchanged_for_pvz(self):
        # Valid individual resume with relaxed title + PVZ snippet is accepted.
        self.assertTrue(
            search_api_parser._is_relevant(
                "https://hh.ru/resume/abcdef1234567890",
                "Продавец-кассир — резюме",
                "Опыт в ПВЗ Ozon 2 года",
            )
        )
        # Vacancy, listing/search, no-ID and catalog titles are still rejected.
        self.assertFalse(
            search_api_parser._is_relevant(
                "https://hh.ru/vacancy/12345678", "Оператор ПВЗ", "Вакансия"
            )
        )
        self.assertFalse(
            search_api_parser._is_relevant(
                "https://hh.ru/search/resume?text=пвз", "Резюме ПВЗ", "опыт"
            )
        )
        self.assertFalse(
            search_api_parser._is_relevant(
                "https://www.avito.ru/irkutsk/rezume", "Резюме ПВЗ", "опыт"
            )
        )
        self.assertFalse(
            search_api_parser._is_relevant(
                "https://hh.ru/resume/abcdef1234567890",
                "Резюме в Иркутске: ПВЗ оператор",
                "Свежие резюме",
            )
        )


class TestResolveProfilesIntegration(unittest.TestCase):
    def test_resolve_profiles_keeps_pvZ_snippets_when_fetch_blocked(self):
        class _Session:
            async def close(self):
                pass

        async def fail_fetch(session, url):
            return None

        items = [
            {
                "id": "1",
                "title": "Продавец-кассир",
                "about": "Опыт в ПВЗ Ozon 2 года",
                "resume_url": "https://hh.ru/resume/1111111111111111",
                "source": "HH.ru",
            },
            {
                "id": "2",
                "title": "Администратор",
                "about": "Пункт выдачи Wildberries, Иркутск",
                "resume_url": "https://hh.ru/resume/2222222222222222",
                "source": "HH.ru",
            },
            {
                "id": "3",
                "title": "Продавец-кассир",
                "about": "Работа в торговом зале магазина",
                "resume_url": "https://hh.ru/resume/3333333333333333",
                "source": "HH.ru",
            },
            {
                "id": "4",
                "title": "Резюме оператора ПВЗ",
                "about": "Свежие резюме в каталоге операторов ПВЗ Иркутска",
                "resume_url": "https://hh.ru/resumes?text=%D0%BF%D0%B2%D0%B7",
                "source": "HH.ru",
            },
        ]

        orig_fetch = aggregator._fetch_page_html
        orig_session = aggregator.common.new_session
        aggregator._fetch_page_html = fail_fetch
        aggregator.common.new_session = lambda: _Session()
        try:
            pvz_out = asyncio.run(
                aggregator.resolve_profiles(
                    [dict(x) for x in items], {"keywords": ["ПВЗ"]}
                )
            )
            non_pvz_out = asyncio.run(
                aggregator.resolve_profiles(
                    [dict(x) for x in items], {"keywords": ["Продавец-кассир"]}
                )
            )
        finally:
            aggregator._fetch_page_html = orig_fetch
            aggregator.common.new_session = orig_session

        pvz_urls = {x["resume_url"] for x in pvz_out}
        self.assertIn("https://hh.ru/resume/1111111111111111", pvz_urls)
        self.assertIn("https://hh.ru/resume/2222222222222222", pvz_urls)
        # Non-PVZ body without PVZ evidence and catalog listing stay banned.
        self.assertNotIn("https://hh.ru/resume/3333333333333333", pvz_urls)
        self.assertNotIn("https://hh.ru/resumes?text=%D0%BF%D0%B2%D0%B7", pvz_urls)

        # Non-PVZ search keeps the exact pre-existing strict bar (unchanged).
        self.assertEqual(non_pvz_out, [])


class TestMirrorParityAndScope(unittest.TestCase):
    def test_root_and_parsers_copies_byte_identical(self):
        for name in ("search_api_parser.py", "hh_parser.py", "aggregator.py"):
            with self.subTest(name=name):
                root_bytes = (Path(ROOT) / name).read_bytes()
                pkg_bytes = (Path(ROOT) / "parsers" / name).read_bytes()
                self.assertEqual(root_bytes, pkg_bytes)

    def test_handlers_role_prompt_has_pvz_example_only_change(self):
        src = (Path(ROOT) / "handlers.py").read_text(encoding="utf-8")
        self.assertIn("Оператор ПВЗ", src)


PVZ_TEST_FILTERS = {
    "city": "Иркутск",
    "keywords": ["Оператор ПВЗ"],
    "keywords_list": ["Оператор ПВЗ"],
    "salary_max": 60000,
}


def _pvz_item(**overrides):
    item = {
        "id": "pvz-1",
        "name": "Иван Смирнов",
        "title": "Оператор ПВЗ",
        "age": 29,
        "city": "Иркутск",
        "salary": 50000,
        "experience_years": 3,
        "skills": ["Wildberries", "Ozon"],
        "about": (
            "г. Иркутск. Опыт работы в пункте выдачи Wildberries 3 года, "
            "приём и выдача заказов Ozon. Обновлено 15.05.2025"
        ),
        "resume_url": "https://hh.ru/resume/9876543210987654",
        "source": "HH.ru",
    }
    item.update(overrides)
    return item


class TestPvzTextCapAndDedup(unittest.TestCase):
    def test_profile_and_llm_text_cap_is_1400_with_essential_fields(self):
        self.assertEqual(aggregator.MAX_PROFILE_CHARS, 1400)
        self.assertEqual(llm_service.MAX_RESUME_TEXT_CHARS, 1400)
        self.assertEqual(common.MAX_RESUME_TEXT_CHARS, 1400)

        long_body = "Описание опыта работы и навыков сотрудника. " * 250
        summary = aggregator._build_summary(
            "Оператор ПВЗ",
            29,
            55000,
            "Опыт работы: 4 г.",
            long_body,
            activity="Обновлено 2025",
            city="Иркутск",
            status="Ищет работу",
            skills=["Wildberries", "Ozon"],
        )
        self.assertIsNotNone(summary)
        self.assertLessEqual(len(summary), 1400)
        for token in (
            "Оператор ПВЗ",
            "Иркутск",
            "55000 ₽",
            "Ищет работу",
            "29 лет",
            "Опыт работы: 4 г.",
            "Обновлено 2025",
            "Wildberries",
        ):
            self.assertIn(token, summary)

        class _FakeSoup:
            def __init__(self, html, parser=None):
                self._html = html

            def __call__(self, tags):
                return []

            def get_text(self, sep=" "):
                return self._html

        orig_bs = aggregator.BeautifulSoup
        aggregator.BeautifulSoup = _FakeSoup
        try:
            capped = aggregator.extract_profile_text("А" * 5000)
            full = aggregator.extract_profile_text("А" * 5000, limit=None)
        finally:
            aggregator.BeautifulSoup = orig_bs
        self.assertEqual(len(capped), 1400)
        self.assertEqual(len(full), 5000)

        compact = llm_service._compact_resumes(
            [
                {
                    "id": "x1",
                    "title": "Оператор ПВЗ",
                    "city": "Иркутск",
                    "salary": 52000,
                    "skills": ["Ozon"],
                    "about": "слово " * 1000,
                }
            ]
        )
        self.assertLessEqual(len(compact[0]["about"]), 1400)
        self.assertEqual(compact[0]["city"], "Иркутск")
        self.assertEqual(compact[0]["salary"], 52000)
        self.assertEqual(compact[0]["skills"], ["Ozon"])

    def test_resolve_profiles_enriched_cap_and_cross_board_dedup(self):
        page_text = (
            "г. Иркутск. Ищет работу. Опыт работы 3 года. Работа с заказами "
            "Wildberries и Ozon, выдача товаров. Обновлено 12.05.2025. "
        ) + ("Подробное описание обязанностей и навыков. " * 200)

        people = [
            ("Иван Петров", 29, 50000, "https://hh.ru/resume/1111111111111111", "HH.ru"),
            ("Иван Петров", 29, 50000, "https://www.avito.ru/irkutsk/rezume/operator_pv_z_2234567890", "Авито"),
            ("Ольга Смирнова", 32, 52000, "https://irkutsk.superjob.ru/resume/operator-pvz-333333333.html", "SuperJob"),
            ("Пётр Сидоров", 35, 54000, "https://hh.ru/resume/4444444444444444", "HH.ru"),
            ("Анна Кузнецова", 26, 51000, "https://www.avito.ru/irkutsk/rezume/operator_pv_z_5555555555", "Авито"),
        ]
        items = [
            _pvz_item(
                id=str(i),
                name=name,
                age=age,
                salary=salary,
                resume_url=url,
                source=source,
                about=f"г. Иркутск. {name}, опыт в ПВЗ Wildberries 3 года, {salary} ₽",
            )
            for i, (name, age, salary, url, source) in enumerate(people)
        ]
        page_by_url = {item["resume_url"]: page_text for item in items}

        async def fake_fetch(session, url):
            return page_by_url[url]

        def fake_extract(html, limit=aggregator.MAX_PROFILE_CHARS):
            return html if limit is None else html[:limit]

        orig_fetch = aggregator._fetch_page_html
        orig_extract = aggregator.extract_profile_text
        orig_exp = aggregator.extract_experience_block
        orig_session = aggregator.common.new_session

        class _Session:
            async def close(self):
                pass

        aggregator._fetch_page_html = fake_fetch
        aggregator.extract_profile_text = fake_extract
        aggregator.extract_experience_block = lambda html: "Опыт работы: 3 г."
        aggregator.common.new_session = lambda: _Session()
        try:
            out = asyncio.run(aggregator.resolve_profiles(items, dict(PVZ_TEST_FILTERS)))
        finally:
            aggregator._fetch_page_html = orig_fetch
            aggregator.extract_profile_text = orig_extract
            aggregator.extract_experience_block = orig_exp
            aggregator.common.new_session = orig_session

        self.assertEqual(len(out), 4)
        self.assertEqual(
            {c["name"] for c in out},
            {"Иван Петров", "Ольга Смирнова", "Пётр Сидоров", "Анна Кузнецова"},
        )
        for c in out:
            self.assertLessEqual(len(c["about"]), 1400)
            self.assertIn("Иркутск", c["about"])
            self.assertIn("2025", c["about"])
            self.assertEqual(c["last_active_year"], 2025)
            self.assertIsNotNone(c["salary"])

    def test_score_resumes_cross_board_dedup_returns_four_distinct_people(self):
        raw = [
            _pvz_item(
                id="a1",
                name="Иван Петров",
                age=29,
                salary=50000,
                resume_url="https://hh.ru/resume/1111111111111111",
                source="HH.ru",
            ),
            _pvz_item(
                id="a2",
                name="иван петров",
                age=29,
                salary=51000,
                resume_url="https://www.avito.ru/irkutsk/rezume/operator_pv_z_2234567890",
                source="Авито",
            ),
            _pvz_item(
                id="b1",
                name="Ольга Смирнова",
                age=32,
                salary=52000,
                resume_url="https://irkutsk.superjob.ru/resume/operator-pvz-333333333.html",
                source="SuperJob",
            ),
            _pvz_item(
                id="b2",
                name="Ольга Смирнова",
                age=32,
                salary=52000,
                resume_url="https://hh.ru/resume/4444444444444444",
                source="HH.ru",
            ),
            _pvz_item(
                id="c1",
                name="Пётр Сидоров",
                age=35,
                salary=54000,
                resume_url="https://hh.ru/resume/5555555555555555",
                source="HH.ru",
            ),
            _pvz_item(
                id="d1",
                name="Анна Кузнецова",
                age=26,
                salary=51000,
                resume_url="https://www.avito.ru/irkutsk/rezume/operator_pv_z_6666666666",
                source="Авито",
            ),
            _pvz_item(
                id="e1",
                name="Сергей Волков",
                age=38,
                salary=53000,
                resume_url="https://irkutsk.superjob.ru/resume/operator-pvz-777777777.html",
                source="SuperJob",
            ),
        ]
        captured = {}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            cands = payload["candidates"]
            captured["llm_ids"] = [c["id"] for c in cands]
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": c["id"],
                            "score": 8,
                            "experience": "3 года в ПВЗ",
                            "pros": ["Опыт ПВЗ"],
                            "risks": [],
                            "question": "Готовы к графику 5/2?",
                        }
                        for c in cands
                    ]
                },
                ensure_ascii=False,
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            result = asyncio.run(
                llm_service.score_resumes(dict(PVZ_TEST_FILTERS), [dict(r) for r in raw])
            )
        finally:
            llm_service._chat_json = orig_chat

        # Cross-site duplicate people never even reach the LLM prompt.
        self.assertEqual(len(captured["llm_ids"]), len(set(captured["llm_ids"])))
        self.assertEqual(len(captured["llm_ids"]), 5)
        self.assertEqual(len(result), 4)
        self.assertEqual(len({c["name"] for c in result}), 4)
        # Every 5 unique people -> 4 cards delivered, none repeated.
        self.assertLessEqual(len({c["name"] for c in result}), 4)


class TestPvzGeoBudgetAndLevel(unittest.TestCase):
    def test_commuter_suburbs_accepted_everywhere(self):
        cases = [
            ("Иркутск", "Ангарск"),
            ("Иркутск", "Шелехов"),
            ("Иркутск", "Усолье-Сибирское"),
            ("Москва", "Химки"),
            ("Москва", "Мытищи"),
            ("Москва", "Балашиха"),
            ("Москва", "Люберцы"),
            ("Новосибирск", "Бердск"),
            ("Екатеринбург", "Верхняя Пышма"),
        ]
        for target, suburb in cases:
            for stamped_city in (target, suburb):
                with self.subTest(target=target, suburb=suburb, stamped=stamped_city):
                    item = _pvz_item(
                        city=stamped_city,
                        about=f"г. {suburb}. Опыт работы в ПВЗ Wildberries 2 года, выдача заказов",
                    )
                    filters = {"city": target, "keywords": ["Оператор ПВЗ"]}
                    self.assertTrue(aggregator._is_geographically_valid(item, filters))
                    self.assertTrue(llm_service._is_geographically_valid(item, filters))

    def test_distant_relocation_rejected_even_with_stamped_target_city(self):
        cases = [
            ("Иркутск", "Москва, готов к переезду"),
            ("Иркутск", "Москва, готов к переезду в Иркутск"),
            ("Иркутск", "г. Санкт-Петербург. Переезд возможен."),
            ("Иркутск", "Красноярск, переезд возможен, работал в ПВЗ"),
            ("Москва", "Иркутск, готов к переезду"),
            ("Новосибирск", "Москва. Переезд возможен, опыт в ПВЗ"),
        ]
        for target, about in cases:
            for city_field in (target, about.split(",")[0].split(".")[0]):
                with self.subTest(target=target, about=about, city=city_field):
                    item = _pvz_item(city=city_field, about=about)
                    filters = {"city": target, "keywords": ["ПВЗ"]}
                    self.assertFalse(aggregator._is_geographically_valid(item, filters))
                    self.assertFalse(llm_service._is_geographically_valid(item, filters))

    def test_budget_plus_15_percent_and_unspecified_salary(self):
        filters = dict(PVZ_TEST_FILTERS, salary_max=50000)
        self.assertTrue(common.pvz_salary_within_budget(_pvz_item(salary=50000), filters))
        self.assertTrue(common.pvz_salary_within_budget(_pvz_item(salary=57500), filters))
        self.assertFalse(common.pvz_salary_within_budget(_pvz_item(salary=57501), filters))
        self.assertFalse(common.pvz_salary_within_budget(_pvz_item(salary=70000), filters))
        self.assertTrue(common.pvz_salary_within_budget(_pvz_item(salary=None), filters))
        # Auto-radar uses `budget` key as well.
        radar_filters = {"budget": 50000}
        self.assertTrue(common.pvz_salary_within_budget({"salary": 55000}, radar_filters))
        self.assertFalse(common.pvz_salary_within_budget({"salary": 60000}, radar_filters))

        items = [
            _pvz_item(id="ok1", name="Ольга Лебедева", salary=57500),
            _pvz_item(id="over", name="Игорь Морозов", salary=58000),
            _pvz_item(id="ok2", name="Анна Орлова", salary=None, about="г. Иркутск. Работа в ПВЗ Wildberries 3 года, выдача заказов Ozon. Зарплата по договорённости. Обновлено 2025"),
        ]

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            ids = [c["id"] for c in payload["candidates"]]
            self.assertNotIn("over", ids)
            return json.dumps(
                {
                    "candidates": [
                        {"id": i, "score": 8, "experience": "ПВЗ", "pros": [], "risks": [], "question": ""}
                        for i in ids
                    ]
                }
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(filters, items))
        finally:
            llm_service._chat_json = orig_chat
        self.assertEqual({c["id"] for c in out}, {"ok1", "ok2"})

    def test_overqualified_executives_rejected_before_llm(self):
        titles = [
            "Региональный директор по развитию ПВЗ",
            "Руководитель сети пунктов выдачи",
            "Директор склада (Wildberries)",
        ]
        items = [
            _pvz_item(
                id=f"boss-{i}",
                name=f"Босс {i}",
                title=title,
                about=f"{title}. г. Иркутск. Управление сетью ПВЗ и пунктов выдачи Wildberries. Обновлено 2025",
            )
            for i, title in enumerate(titles)
        ]
        for item in items:
            self.assertTrue(llm_service.is_overqualified(item))
            self.assertFalse(aggregator._passes_pvz_strict(item, PVZ_TEST_FILTERS))

        called = {"n": 0}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            called["n"] += 1
            return '{"candidates": []}'

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(dict(PVZ_TEST_FILTERS), items))
        finally:
            llm_service._chat_json = orig_chat
        self.assertEqual(out, [])
        self.assertEqual(called["n"], 0)


class TestPvzAntiGarbage(unittest.TestCase):
    def _assert_rejected_everywhere(self, item, label):
        filters = dict(PVZ_TEST_FILTERS)
        with self.subTest(case=label, layer="aggregator_strict"):
            self.assertFalse(aggregator._passes_pvz_strict(item, filters))
        with self.subTest(case=label, layer="llm_eligible"):
            self.assertFalse(llm_service._is_pvz_eligible(item, filters))

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            return json.dumps(
                {
                    "candidates": [
                        {"id": c["id"], "score": 10, "experience": "ПВЗ", "pros": [], "risks": [], "question": ""}
                        for c in payload["candidates"]
                    ]
                }
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            with self.subTest(case=label, layer="score_resumes"):
                out = asyncio.run(llm_service.score_resumes(filters, [dict(item)]))
                self.assertEqual(out, [], f"{label} should be dropped by score_resumes")
        finally:
            llm_service._chat_json = orig_chat

    def test_vacancy_text_and_urls_rejected(self):
        cases = [
            ("trebuetsya", _pvz_item(about="Требуется оператор ПВЗ в пункт выдачи Wildberries")),
            ("predlagaem", _pvz_item(about="Мы предлагаем работу в ПВЗ Ozon, высокая зарплата")),
            ("usloviya", _pvz_item(about="Условия работы в пункте выдачи Wildberries: график 2/2")),
            ("url_vacancy", _pvz_item(resume_url="https://hh.ru/vacancy/12345678")),
            ("url_vacancies", _pvz_item(resume_url="https://hh.ru/vacancies/12345678")),
            ("url_vakansii", _pvz_item(resume_url="https://irkutsk.superjob.ru/vakansii/pvz-1234567.html")),
        ]
        for label, item in cases:
            self._assert_rejected_everywhere(item, label)

    def test_catalog_inactive_and_stale_rejected_while_2024_kept(self):
        cases = [
            ("catalog_baza", _pvz_item(title="База резюме — операторы ПВЗ", about="База резюме Иркутска: оператор ПВЗ Wildberries")),
            ("catalog_naydeno", _pvz_item(about="Найдено резюме по запросу ПВЗ: 120 анкет в Иркутске")),
            ("catalog_url", _pvz_item(resume_url="https://hh.ru/resumes/12345678")),
            ("inactive", _pvz_item(about="Опыт в ПВЗ Ozon 3 года, не ищет работу сейчас")),
            ("inactive_nbsp", _pvz_item(about="Опыт в ПВЗ Ozon 3 года, не\u00a0ищет\u00a0работу")),
            ("stale_2023", _pvz_item(about="Опыт работы в ПВЗ Wildberries 3 года. Обновлено 20.12.2023")),
            ("stale_2022", _pvz_item(about="Пункт выдачи Ozon, выдача заказов. Был на сайте 10.03.2022")),
            ("stale_field_2021", _pvz_item(last_active_year=2021, about="г. Иркутск. Пункт выдачи Wildberries, выдача заказов Ozon и учёт товара.")),
        ]
        for label, item in cases:
            self._assert_rejected_everywhere(item, label)

        for year in (2024, 2025, 2026):
            with self.subTest(fresh_year=year):
                item = _pvz_item(
                    id=f"y{year}",
                    last_active_year=year,
                    about=f"г. Иркутск. Опыт работы в ПВЗ Wildberries и Ozon 3 года, выдача заказов. Обновлено 12.05.{year}",
                )
                self.assertFalse(common.is_pvz_stale(item))
                self.assertTrue(aggregator._passes_pvz_strict(item, PVZ_TEST_FILTERS))
                self.assertTrue(llm_service._is_pvz_eligible(item, PVZ_TEST_FILTERS))

    def test_filler_and_under_18_rejected_while_18_kept(self):
        filler1 = _pvz_item(
            title="Сотрудник", about="Ищу работу", salary=None, experience_years=None, skills=[]
        )
        filler2 = _pvz_item(
            title="Оператор ПВЗ", about="Оператор ПВЗ", salary=None, experience_years=None, skills=[]
        )
        self._assert_rejected_everywhere(filler1, "filler_2_words")
        self._assert_rejected_everywhere(filler2, "filler_title_echo")

        under_age_field = _pvz_item(age=17, id="u17")
        under_age_text = _pvz_item(
            id="u16",
            age=None,
            about="Возраст: 16 лет. г. Иркутск. Помогал в пункте выдачи ПВЗ Wildberries.",
        )
        under_birth = _pvz_item(
            id="u2012",
            age=None,
            about="2012 г. р. г. Иркутск. Хочу работать оператором ПВЗ Wildberries и Ozon.",
        )
        self._assert_rejected_everywhere(under_age_field, "age_17_field")
        self._assert_rejected_everywhere(under_age_text, "age_16_text")
        self._assert_rejected_everywhere(under_birth, "birth_2012")

        # 18+ and non-underage experience phrases pass.
        adult18 = _pvz_item(id="a18", age=18)
        self.assertTrue(aggregator._passes_pvz_strict(adult18, PVZ_TEST_FILTERS))
        self.assertFalse(common.candidate_is_under_18({"about": "Опыт работы в ПВЗ Wildberries 2 года"}))
        self.assertTrue(common.candidate_is_under_18({"about": "16 лет, г. Иркутск, ищу подработку в ПВЗ"}))

    def test_resolve_profiles_rejects_garbage_end_to_end(self):
        items = [
            _pvz_item(id="good", name="Мария Фёдорова", age=30, salary=50000, resume_url="https://hh.ru/resume/1010101010101010"),
            _pvz_item(id="vac", name="Вакансия", title="Требуется оператор ПВЗ", about="Требуется сотрудник в ПВЗ Ozon, мы предлагаем оклад", resume_url="https://hh.ru/vacancy/12345678"),
            _pvz_item(id="cat", name="Каталог", title="База резюме ПВЗ", about="База резюме операторов ПВЗ в Иркутске найдено резюме много", resume_url="https://hh.ru/resumes/22222222"),
            _pvz_item(id="old", name="Старый Кандидат", age=45, salary=45000, about="г. Иркутск. ПВЗ Wildberries опыт. Обновлено 12.03.2023", resume_url="https://hh.ru/resume/3030303030303030"),
            _pvz_item(id="young", name="Юный Кандидат", age=16, salary=30000, resume_url="https://hh.ru/resume/4040404040404040"),
            _pvz_item(id="inact", name="Неактивный Кандидат", age=33, salary=50000, about="ПВЗ Wildberries опыт 3 года, не ищет работу", resume_url="https://hh.ru/resume/5050505050505050"),
        ]

        async def fail_fetch(session, url):
            return None

        orig_fetch = aggregator._fetch_page_html
        orig_session = aggregator.common.new_session

        class _Session:
            async def close(self):
                pass

        aggregator._fetch_page_html = fail_fetch
        aggregator.common.new_session = lambda: _Session()
        try:
            out = asyncio.run(aggregator.resolve_profiles(items, dict(PVZ_TEST_FILTERS)))
        finally:
            aggregator._fetch_page_html = orig_fetch
            aggregator.common.new_session = orig_session

        self.assertEqual([c["id"] for c in out], ["good"])


class TestPvzSerperPreFilterAndHhFallback(unittest.TestCase):
    @staticmethod
    def _fake_session_factory():
        class _Session:
            async def close(self):
                pass

        return lambda: _Session()

    def _run_serper_with_organic(self, filters, organic, limit=25):
        calls = []

        async def fake_serper_query(session, query, num):
            calls.append(query)
            if len(calls) == 1:
                return {"organic": organic}
            return {"organic": []}

        orig_query = search_api_parser._serper_query
        orig_session = common.new_session
        trace = diagnostics.DiagnosticTrace(filters=filters)
        token = diagnostics.set_trace(trace)
        search_api_parser._serper_query = fake_serper_query
        common.new_session = self._fake_session_factory()
        try:
            out = asyncio.run(search_api_parser._serper_search(filters, limit))
        finally:
            search_api_parser._serper_query = orig_query
            common.new_session = orig_session
            diagnostics.reset_trace(token)
        return out, trace, calls

    def test_serper_keeps_prodavec_kassir_wildberries_for_pvz_ozon_search(self):
        filters = {"city": "Иркутск", "keywords": ["Оператор ПВЗ ozon"]}
        good = [
            (
                "https://hh.ru/resume/abcdef1234567890",
                "Продавец-кассир",
                "Wildberries",
            ),
            (
                "https://www.avito.ru/irkutsk/rezume/prodavec_kassir_2234567890",
                "Иван Петров",
                "Кассир в пункте выдачи заказов",
            ),
            (
                "https://irkutsk.superjob.ru/resume/prodavec-kassir-333333333.html",
                "Сотрудник магазина",
                "Администратор торгового зала, касса",
            ),
            (
                "https://gorodrabot.ru/resume/12345678",
                "Менеджер по работе с клиентами",
                "Вайлдберриз, приёмка товара",
            ),
            (
                "https://careerist.ru/resume/12345678",
                "Работник склада",
                "Кладовщик на складе маркетплейса",
            ),
            (
                "https://profi.ru/irkutsk/profile/ivan-petrov-12345678/",
                "Менеджер",
                "WB выдача заказов",
            ),
        ]
        bad = [
            ("https://hh.ru/vacancy/12345678", "Оператор ПВЗ", "Ozon Wildberries"),
            (
                "https://irkutsk.hh.ru/vakansii/operator-pvz-1234567.html",
                "ПВЗ вакансии",
                "Wildberries Ozon",
            ),
            (
                "https://hh.ru/resumes/operator-pvz",
                "База резюме ПВЗ",
                "Найдено резюме операторов Ozon",
            ),
        ]
        organic = [
            {"link": u, "title": t, "snippet": s} for u, t, s in good + bad
        ]
        # Pad with 0? No: exact 9 organic like production ("найдено 9, отобрано 0").
        self.assertEqual(len(organic), 9)

        out, trace, _calls = self._run_serper_with_organic(filters, organic)
        kept_in_trace = sum(entry.get("kept", 0) for entry in trace.serper)
        first = trace.serper[0]
        self.assertEqual(first["http"], 200)
        self.assertEqual(first["organic"], 9)
        self.assertGreater(first["kept"], 0)
        self.assertEqual(first["kept"], 6)
        self.assertEqual(kept_in_trace, 6)
        self.assertEqual(len(out), 6)

        urls = {c["resume_url"] for c in out}
        self.assertEqual(urls, {u for u, _t, _s in good})
        first_hit = next(
            c for c in out if c["resume_url"] == "https://hh.ru/resume/abcdef1234567890"
        )
        self.assertEqual(first_hit["title"], "Продавец-кассир")
        self.assertEqual(first_hit["about"], "Wildberries")

    def test_is_pvz_relevant_keyword_list_and_url_exclusions(self):
        good_url = "https://hh.ru/resume/abcdef1234567890"
        keywords = [
            "пвз", "пункт", "выдачи", "wildberries", "вайлдберриз", "wb",
            "ozon", "озон", "маркет", "продавец", "кассир", "администратор",
            "оператор", "менеджер", "кладовщик",
        ]
        for kw in keywords:
            with self.subTest(kw=kw):
                self.assertTrue(
                    search_api_parser._is_pvz_relevant(good_url, "Резюме", f"Опыт: {kw.upper()}")
                )
                self.assertTrue(
                    search_api_parser._is_pvz_relevant(good_url, f"Ищу {kw}", "краткое описание")
                )

        # User role tokens ("оператор", "ozon") are NOT required in title/snippet.
        self.assertTrue(
            search_api_parser._is_pvz_relevant(
                "https://www.avito.ru/irkutsk/rezume/tovaroved_2234567890",
                "Кладовщик",
                "Работа с товарами Wildberries",
            )
        )

        banned_cases = [
            ("https://hh.ru/vacancy/12345678", "ПВЗ", "продавец"),
            ("https://hh.ru/vacancies/12345678", "ПВЗ", "продавец"),
            ("https://hh.ru/vakansii/12345678", "ПВЗ", "продавец"),
            ("https://avito.ru/irkutsk/vakansii/1234567", "ПВЗ", "продавец"),
            ("https://hh.ru/resumes/", "ПВЗ", "продавец"),
            ("https://hh.ru/resumes/operator", "ПВЗ", "продавец"),
            ("https://hh.ru/resume", "ПВЗ", "продавец"),
            ("https://hh.ru/search/resume?text=пвз", "ПВЗ", "продавец"),
            ("https://www.avito.ru/irkutsk/rezume", "ПВЗ", "продавец"),
            (
                "https://www.avito.ru/irkutsk/rezume/pvz-ASgBAg12345678",
                "ПВЗ",
                "продавец",
            ),
            (
                "https://www.avito.ru/irkutsk/rezume/pvz_2234567890?p=2",
                "ПВЗ",
                "продавец",
            ),
            ("https://not-a-board.ru/resume/12345678", "ПВЗ", "продавец"),
            # Valid URL, but zero PVZ/retail keywords in title/snippet.
            (good_url, "Сварщик", "Сварка металла на производстве"),
            # Catalog title markers are still rejected.
            (good_url, "База резюме — ПВЗ", "Wildberries"),
        ]
        for url, title, snippet in banned_cases:
            with self.subTest(banned=url, title=title):
                self.assertFalse(search_api_parser._is_pvz_relevant(url, title, snippet))

    def test_non_pvz_serper_pre_filter_still_uses_strict_is_relevant(self):
        filters = {"city": "Иркутск", "keywords": ["сварщик"]}
        organic = [
            {
                "link": "https://irkutsk.superjob.ru/resume/svarchik-333333333.html",
                "title": "Продавец-кассир",
                "snippet": "Wildberries",
            }
        ]
        out, trace, _ = self._run_serper_with_organic(filters, organic)
        self.assertEqual(out, [])
        self.assertEqual(trace.serper[0]["kept"], 0)

    def test_serper_pvz_hits_survive_aggregator_and_reach_llm(self):
        filters = {
            "city": "Иркутск",
            "keywords": ["Оператор ПВЗ ozon"],
            "salary_max": 60000,
        }
        organic = [
            {
                "link": "https://hh.ru/resume/1111111111111111",
                "title": "Продавец-кассир",
                "snippet": "Wildberries",
            },
            {
                "link": "https://www.avito.ru/irkutsk/rezume/prodavec_2234567890",
                "title": "Администратор пункта выдачи",
                "snippet": "Пункт выдачи Ozon, учёт товара и касса",
            },
            {
                "link": "https://irkutsk.superjob.ru/resume/manager-333333333.html",
                "title": "Менеджер по работе с клиентами",
                "snippet": "WB, консультирование клиентов ПВЗ",
            },
        ]
        serper_out, _trace, _ = self._run_serper_with_organic(filters, organic)
        self.assertEqual(len(serper_out), 3)

        async def fail_fetch(session, url):
            return None

        orig_fetch = aggregator._fetch_page_html
        orig_session = common.new_session
        aggregator._fetch_page_html = fail_fetch
        common.new_session = self._fake_session_factory()
        try:
            resolved = asyncio.run(
                aggregator.resolve_profiles(serper_out, dict(filters))
            )
        finally:
            aggregator._fetch_page_html = orig_fetch
            common.new_session = orig_session

        self.assertEqual(len(resolved), 3)
        # Even the 1-word brand snippet "Wildberries" is not treated as 2-word filler.
        for c in resolved:
            self.assertTrue(llm_service._is_pvz_eligible(c, filters))
        self.assertIn("Wildberries", {c.get("about") for c in resolved})

        seen_llm_ids = []

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            cands = payload["candidates"]
            seen_llm_ids.extend(c["id"] for c in cands)
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": c["id"],
                            "score": 8,
                            "experience": "Опыт в ПВЗ / ритейле",
                            "pros": ["Релевантный опыт"],
                            "risks": [],
                            "question": "Когда готовы выйти?",
                        }
                        for c in cands
                    ]
                },
                ensure_ascii=False,
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            scored = asyncio.run(llm_service.score_resumes(filters, resolved))
        finally:
            llm_service._chat_json = orig_chat

        self.assertEqual(len(seen_llm_ids), 3)
        self.assertEqual(len(scored), 3)

    def test_hh_regional_pvz_fallback_returns_resumes_with_any_logic(self):
        filters = {"city": "Иркутск", "keywords": ["Оператор ПВЗ ozon"]}
        api_calls = []
        phrase_ids = {
            "оператор ПВЗ": "1010101010101010",
            "пункт выдачи": "2020202020202020",
            "Wildberries": "3030303030303030",
            "Ozon": "4040404040404040",
        }

        async def fake_fetch_json(session, url, params=None, headers=None, **kw):
            params = dict(params or {})
            api_calls.append(params)
            # Simulate regional Irkutsk HH behaviour: strict AND on multi-word
            # phrases returns 0 resumes; OR logic / short phrases find people.
            phrase = params.get("text")
            if params.get("text.logic") == "all" and phrase in ("оператор ПВЗ", "пункт выдачи"):
                return {"items": []}
            rid = phrase_ids.get(phrase)
            if not rid:
                return {"items": []}
            return {
                "items": [
                    {
                        "id": rid,
                        "first_name": "Иван",
                        "last_name": f"Петров{rid[:2]}",
                        "title": "Продавец-кассир ПВЗ",
                        "area": {"name": "Иркутск"},
                        "salary": {"amount": 48000},
                        "skills": [{"name": "Wildberries"}],
                        "alternate_url": f"https://hh.ru/resume/{rid}",
                    }
                ]
            }

        async def fake_fetch_html(session, url, params=None, headers=None, **kw):
            return "<html><body></body></html>"

        class _Session:
            async def close(self):
                pass

        orig_json = common.fetch_json
        orig_html = common.fetch_html
        orig_session = common.new_session
        orig_resolve = hh_parser._resolve_area

        async def fake_resolve(session, city):
            return 64

        common.fetch_json = fake_fetch_json
        common.fetch_html = fake_fetch_html
        common.new_session = lambda: _Session()
        hh_parser._resolve_area = fake_resolve
        try:
            out = asyncio.run(hh_parser.search_resumes(filters, limit=25))
        finally:
            common.fetch_json = orig_json
            common.fetch_html = orig_html
            common.new_session = orig_session
            hh_parser._resolve_area = orig_resolve

        self.assertGreater(len(out), 0)
        self.assertEqual(len(out), 4)
        self.assertEqual(len({c["resume_url"] for c in out}), 4)
        self.assertEqual({p["text"] for p in api_calls}, set(phrase_ids))
        for params in api_calls:
            self.assertEqual(params["text.logic"], "any")
            self.assertEqual(params["area"], 64)
            self.assertEqual(params["order_by"], "publication_time")


if __name__ == "__main__":
    unittest.main(verbosity=2)
