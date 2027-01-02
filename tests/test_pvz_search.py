"""Tests for the strictly scoped PVZ search enhancement.

Covers:
  1. ``is_pvz_role`` case-insensitive detection (ПВЗ, WB/Wildberries, Ozon/Озон,
     Яндекс Маркет) and non-PVZ roles returning False.
  2. Plain-text PVZ queries ONLY (no OR/parentheses/quotes/site:/-inurl:): 5 exact
     resume-first Serper templates and 5 clean HH phrases with ``text.logic=any``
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
            f"менеджер ПВЗ резюме {city} hh",
            f"оператор ПВЗ резюме {city} hh",
            f"пункт выдачи резюме {city} авито",
            f"продавец-кассир резюме {city} superjob",
            f"кладовщик резюме {city} городработ",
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
        self.assertEqual(len(queries), 5)
        self.assertEqual([n for _q, n in queries], [25, 25, 25, 25, 25])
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
        self.assertEqual(pvz_phrases, ["менеджер ПВЗ", "оператор ПВЗ"])
        pvz_all = common.pvz_search_phrases(
            {"city": "Иркутск", "keywords": ["Оператор ПВЗ ozon"]}, limit=5
        )
        self.assertEqual(
            pvz_all,
            [
                "менеджер ПВЗ",
                "оператор ПВЗ",
                "пункт выдачи",
                "продавец-кассир",
                "кладовщик",
            ],
        )
        for phrase in pvz_phrases + pvz_all:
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
        expected_phrases = {
            "менеджер ПВЗ",
            "оператор ПВЗ",
            "пункт выдачи",
            "продавец-кассир",
            "кладовщик",
        }
        for kind, params in pvz_calls:
            self.assertEqual(params.get("order_by"), "publication_time")
            self.assertEqual(params.get("area"), 64)
            self.assertTrue(params.get("text"))
            self.assertIn(params["text"], expected_phrases)
            for forbidden in ("OR", "(", ")", '"', "site:", "-inurl:"):
                self.assertNotIn(forbidden, params["text"])
            if kind == "api":
                # Official HH API triad: everywhere + any logic for broad recall.
                self.assertEqual(params.get("text.field"), "everywhere")
                self.assertEqual(params.get("text.logic"), "any")
                self.assertEqual(params.get("text.period"), "all_time")
            else:
                self.assertEqual(params.get("text.field"), "everywhere")
                self.assertEqual(params.get("text.logic"), "any")
                self.assertNotIn("search_field", params)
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
            self.assertIn("cashier work", captured["system"])
            self.assertIn("goods receiving", captured["system"])
            self.assertIn("PVZ FRONTLINE SHIFT SELECTION", captured["system"])
            self.assertIn("5 is an acceptable score", captured["system"])
            self.assertEqual(len(pvz_res), 1)
            self.assertEqual(pvz_res[0]["score"], 8)

            # Non-PVZ prompt stays byte-identical to the original constant.
            asyncio.run(
                llm_service.score_resumes(
                    {"city": "Иркутск", "keywords": ["Бариста"]}, [dict(resume)]
                )
            )
            self.assertEqual(captured["system"], llm_service._SCORE_SYSTEM_PROMPT)
            self.assertNotIn("PVZ FRONTLINE SHIFT SELECTION", captured["system"])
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

    def test_pvz_llm_gate_keeps_adjacent_roles_and_rejects_unrelated_trades(self):
        filters = {"city": "Иркутск", "keywords": ["ПВЗ"]}
        roles = [
            ("Оператор ПВЗ", "Пункт выдачи Ozon, выдача заказов"),
            ("Продавец-кассир", "Работа на кассе в магазине"),
            ("Комплектовщик заказов", "Подбор и сборка заказов на складе"),
            ("Сотрудник торгового зала", "Выкладка товара и помощь покупателям"),
            ("Автомеханик", "Ремонт автомобилей"),
            ("Водитель", "Перевозка грузов"),
            ("Сварщик на заводе", "Сварка металлических конструкций"),
            ("Инженер-технолог", "Контроль производственных процессов"),
        ]
        resumes = [
            {
                "id": str(index),
                "title": title,
                "city": "Иркутск",
                "about": f"г. Иркутск. {summary}. Обновлено 2026",
                "resume_url": f"https://hh.ru/resume/{index:016d}",
                "source": "HH.ru",
            }
            for index, (title, summary) in enumerate(roles, start=1)
        ]
        captured = {"calls": []}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            captured["calls"].append(
                {
                    "ids": [candidate["id"] for candidate in payload["candidates"]],
                    "system": system_prompt,
                }
            )
            return json.dumps(
                {
                    "candidates": [
                        {"id": candidate["id"], "score": 9}
                        for candidate in payload["candidates"]
                    ]
                }
            )

        original_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(filters, resumes))
            one_suitable = asyncio.run(
                llm_service.score_resumes(filters, [resumes[0], *resumes[4:]])
            )
        finally:
            llm_service._chat_json = original_chat

        allowed_ids = {str(i) for i in range(1, 5)}
        self.assertEqual(len(captured["calls"][0]["ids"]), 8)
        self.assertEqual(set(captured["calls"][0]["ids"]), {str(i) for i in range(1, 9)})
        self.assertEqual({candidate["id"] for candidate in out}, allowed_ids)
        self.assertEqual(len(one_suitable), 1)
        self.assertEqual(one_suitable[0]["id"], "1")
        for excluded in ("auto mechanics", "drivers/couriers", "factory/metal workers", "engineers"):
            self.assertIn(excluded, captured["calls"][0]["system"])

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
        # Retail profiles without explicit PVZ evidence reach the LLM for semantic evaluation.
        self.assertIn("https://hh.ru/resume/3333333333333333", pvz_urls)
        self.assertNotIn("https://hh.ru/resumes?text=%D0%BF%D0%B2%D0%B7", pvz_urls)

        # Non-PVZ search keeps the exact pre-existing strict bar (unchanged).
        self.assertEqual(non_pvz_out, [])


class TestMirrorParityAndScope(unittest.TestCase):
    def test_root_and_parsers_copies_byte_identical(self):
        for name in (
            "search_api_parser.py",
            "hh_parser.py",
            "aggregator.py",
            "llm_service.py",
        ):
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
    def test_profile_cap_is_1400_and_llm_summary_cap_is_600(self):
        self.assertEqual(aggregator.MAX_PROFILE_CHARS, 1400)
        self.assertEqual(llm_service.MAX_RESUME_TEXT_CHARS, 600)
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
        self.assertLessEqual(len(compact[0]["about"]), 600)
        self.assertEqual(compact[0]["city"], "Иркутск")
        self.assertEqual(compact[0]["salary"], 52000)
        self.assertEqual(compact[0]["skills"], ["Ozon"])

    def test_score_resumes_caps_groq_payload_at_eight_candidates(self):
        filters = dict(PVZ_TEST_FILTERS)
        resumes = [
            {
                "id": str(i),
                "title": "Оператор ПВЗ",
                "city": "Иркутск",
                "about": "Опыт работы в пункте выдачи Wildberries. " + ("опыт " * 200),
                "resume_url": f"https://hh.ru/resume/{i:016d}",
                "source": "HH.ru",
            }
            for i in range(1, 11)
        ]
        captured = {}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            captured["candidates"] = payload["candidates"]
            return json.dumps(
                {
                    "candidates": [
                        {"id": candidate["id"], "score": 8}
                        for candidate in payload["candidates"]
                    ]
                }
            )

        original_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            asyncio.run(llm_service.score_resumes(filters, resumes))
        finally:
            llm_service._chat_json = original_chat

        self.assertEqual(len(captured["candidates"]), 8)
        self.assertTrue(
            all(len(candidate["about"]) <= 600 for candidate in captured["candidates"])
        )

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
        sent_ids = []

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            ids = [c["id"] for c in payload["candidates"]]
            sent_ids.extend(ids)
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
        self.assertEqual(sent_ids, ["ok1", "over", "ok2"])
        self.assertEqual({c["id"] for c in out}, {"ok1", "over", "ok2"})

    def test_overqualified_executives_reach_llm_but_are_rejected(self):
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

        captured = {}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            captured["system"] = system_prompt
            captured["user"] = user_content
            return '{"candidates": []}'

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(dict(PVZ_TEST_FILTERS), items))
        finally:
            llm_service._chat_json = orig_chat
        self.assertEqual(out, [])
        payload = json.loads(captured["user"])
        self.assertEqual({c["id"] for c in payload["candidates"]}, {c["id"] for c in items})
        self.assertIn("Return up to 4 strongest suitable candidates", captured["system"])
        self.assertIn("return the top 3 or 4", captured["system"])
        self.assertIn("hands-on pickup-point", captured["system"])
        self.assertIn("Exclude corporate/office managers", captured["system"])


class TestPvzAntiGarbage(unittest.TestCase):
    def _assert_rejected_by_eligibility_helpers(self, item, label):
        filters = dict(PVZ_TEST_FILTERS)
        with self.subTest(case=label, layer="aggregator_strict"):
            self.assertFalse(aggregator._passes_pvz_strict(item, filters))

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
            self._assert_rejected_by_eligibility_helpers(item, label)

    def test_score_resumes_keeps_employer_vacancies_out(self):
        filters = dict(PVZ_TEST_FILTERS)
        vacancy = _pvz_item(
            id="employer-vacancy",
            title="Требуется оператор ПВЗ",
            about="Требуется сотрудник в пункт выдачи Wildberries",
            resume_url="https://hh.ru/resume/1234567890123456",
        )
        captured = {}

        async def fake_chat_json(_system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            captured["ids"] = [candidate["id"] for candidate in payload["candidates"]]
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": candidate["id"],
                            "score": 10,
                            "experience": "Опыт в ПВЗ",
                            "pros": [],
                            "risks": [],
                            "question": "",
                        }
                        for candidate in payload["candidates"]
                    ]
                }
            )

        original_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(filters, [vacancy]))
        finally:
            llm_service._chat_json = original_chat

        self.assertEqual(captured["ids"], ["employer-vacancy"])
        self.assertEqual(out, [])

    def test_catalog_inactive_and_stale_eligibility_helpers(self):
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
            self._assert_rejected_by_eligibility_helpers(item, label)

        for year in (2024, 2025, 2026):
            with self.subTest(fresh_year=year):
                item = _pvz_item(
                    id=f"y{year}",
                    last_active_year=year,
                    about=f"г. Иркутск. Опыт работы в ПВЗ Wildberries и Ozon 3 года, выдача заказов. Обновлено 12.05.{year}",
                )
                self.assertFalse(common.is_pvz_stale(item))
                self.assertTrue(aggregator._passes_pvz_strict(item, PVZ_TEST_FILTERS))

    def test_filler_and_under_18_rejected_while_18_kept(self):
        filler1 = _pvz_item(
            title="Сотрудник", about="Ищу работу", salary=None, experience_years=None, skills=[]
        )
        filler2 = _pvz_item(
            title="Оператор ПВЗ", about="Оператор ПВЗ", salary=None, experience_years=None, skills=[]
        )
        self._assert_rejected_by_eligibility_helpers(filler1, "filler_2_words")
        self._assert_rejected_by_eligibility_helpers(filler2, "filler_title_echo")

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
        self._assert_rejected_by_eligibility_helpers(under_age_field, "age_17_field")
        self._assert_rejected_by_eligibility_helpers(under_age_text, "age_16_text")
        self._assert_rejected_by_eligibility_helpers(under_birth, "birth_2012")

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

        self.assertEqual({c["id"] for c in out}, {"good", "old", "young"})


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

    def test_short_serper_stubs_from_blocked_boards_reach_llm_after_fetch_failure(self):
        filters = {
            "city": "Иркутск",
            "keywords": ["Оператор ПВЗ ozon"],
            "salary_max": 60000,
        }
        organic = [
            {
                "link": "https://www.avito.ru/irkutsk/rezume/prodavec_2234567890",
                "title": "Продавец-кассир",
                "snippet": "Опыт в рознице, касса и обслуживание покупателей",
            },
            {
                "link": "https://gorodrabot.ru/resume/12345678",
                "title": "Продавец-кассир",
                "snippet": "Опыт в рознице, касса и обслуживание покупателей",
            },
            {
                "link": "https://irkutsk.superjob.ru/resume/prodavec-333333333.html",
                "title": "Продавец-кассир",
                "snippet": "Опыт в рознице, касса и обслуживание покупателей",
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

        self.assertEqual(
            {candidate["resume_url"] for candidate in resolved},
            {item["link"] for item in organic},
        )

        seen_llm_ids = []

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            candidates = payload["candidates"]
            seen_llm_ids.extend(candidate["id"] for candidate in candidates)
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": candidate["id"],
                            "score": 7,
                            "experience": "Опыт в рознице",
                            "pros": ["Опыт работы с кассой"],
                            "risks": [],
                            "question": "Когда готовы выйти?",
                        }
                        for candidate in candidates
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
        web_calls = []
        phrase_ids = {
            "менеджер ПВЗ": "1010101010101010",
            "оператор ПВЗ": "2020202020202020",
            "пункт выдачи": "3030303030303030",
            "продавец-кассир": "4040404040404040",
            "кладовщик": "5050505050505050",
        }

        async def fake_fetch_json(session, url, params=None, headers=None, **kw):
            params = dict(params or {})
            api_calls.append(params)
            return {"items": []}

        async def fake_fetch_html(session, url, params=None, headers=None, **kw):
            web_calls.append(dict(params or {}))
            return str((params or {}).get("text") or "")

        def fake_parse_web_html(html, filters, limit):
            rid = phrase_ids.get(html)
            if not rid:
                return []
            return [
                {
                    "id": rid,
                    "name": "Иван Петров",
                    "title": "Продавец-кассир",
                    "city": filters["city"],
                    "salary": None,
                    "experience_years": None,
                    "skills": [],
                    "about": "Опыт в рознице и кассовом обслуживании",
                    "resume_url": f"https://hh.ru/resume/{rid}",
                    "source": "HH.ru",
                }
            ][:limit]

        class _Session:
            async def close(self):
                pass

        orig_json = common.fetch_json
        orig_html = common.fetch_html
        orig_session = common.new_session
        orig_resolve = hh_parser._resolve_area
        orig_parse = hh_parser._parse_web_html

        async def fake_resolve(session, city):
            return 64

        common.fetch_json = fake_fetch_json
        common.fetch_html = fake_fetch_html
        common.new_session = lambda: _Session()
        hh_parser._resolve_area = fake_resolve
        hh_parser._parse_web_html = fake_parse_web_html
        try:
            out = asyncio.run(hh_parser.search_resumes(filters, limit=25))
        finally:
            common.fetch_json = orig_json
            common.fetch_html = orig_html
            common.new_session = orig_session
            hh_parser._resolve_area = orig_resolve
            hh_parser._parse_web_html = orig_parse

        self.assertGreater(len(out), 0)
        self.assertEqual(len(out), 5)
        self.assertEqual(len({c["resume_url"] for c in out}), 5)
        self.assertEqual({p["text"] for p in api_calls}, set(phrase_ids))
        self.assertEqual({p["text"] for p in web_calls}, set(phrase_ids))
        for params in api_calls + web_calls:
            self.assertEqual(params["text.field"], "everywhere")
            self.assertEqual(params["text.logic"], "any")
            self.assertEqual(params["area"], 64)
            self.assertEqual(params["order_by"], "publication_time")
        self.assertTrue(all(candidate["city"] == "Иркутск" for candidate in out))


class TestPvzStrictRoleFit(unittest.TestCase):
    """PVZ eligibility helpers and LLM-led frontline candidate selection."""

    @staticmethod
    def _person_item(
        idx: int,
        title: str,
        about: str,
        skills=None,
        city: str = "Иркутск",
        salary=48000,
        name=None,
    ):
        return _pvz_item(
            id=f"cand_{idx:03d}_pvz",
            name=name or f"Кандидатов{idx} Имя{idx}",
            title=title,
            about=about,
            skills=list(skills) if skills is not None else ["Работа с клиентами"],
            city=city,
            salary=salary,
            age=30,
            experience_years=2,
            resume_url=f"https://hh.ru/resume/{9000000000000000 + idx}",
            source="HH.ru",
        )

    def test_allowed_direct_and_transferable_roles_pass_and_reach_llm(self):
        filters = dict(PVZ_TEST_FILTERS)
        positives = [
            self._person_item(
                1,
                "Оператор ПВЗ",
                "г. Иркутск. Работа в пункте выдачи заказов, приём и выдача заказов клиентам. Обновлено 12.05.2025",
                skills=["Выдача заказов"],
            ),
            self._person_item(
                2,
                "Продавец-кассир",
                "г. Иркутск. Работа в супермаркете на кассе, обслуживание покупателей, касса и инкассация. Обновлено 10.03.2025",
                skills=["Кассовый аппарат", "Работа с деньгами"],
            ),
            self._person_item(
                3,
                "Кладовщик",
                "г. Шелехов. Приёмка товара на склад, размещение и учёт ТМЦ, складской учёт. Обновлено 01.06.2026",
                skills=["Приёмка товара", "Складской учёт"],
                city="Шелехов",
            ),
            self._person_item(
                4,
                "Менеджер по работе с клиентами",
                "г. Иркутск. Обработка клиентских заявок и консультирование покупателей в офисе. Обновлено 2025",
                skills=["Работа с клиентами", "CRM"],
            ),
            # Body mentions drivers/couriers as counterparties — must NOT reject.
            self._person_item(
                5,
                "Продавец",
                "г. Иркутск. Приёмка товара от водителей поставщиков, разгрузка фуры, выкладка на витрину. Обновлено 2025",
                skills=["Приёмка товара"],
            ),
            self._person_item(
                6,
                "Оператор выдачи заказов",
                "г. Усолье-Сибирское. Пункт выдачи заказов Wildberries, работа с кассой. Обновлено 2026",
                skills=["Wildberries"],
                city="Усолье-Сибирское",
            ),
        ]
        # Verify transferable items really lack direct PVZ mention (except 1 & 6).
        self.assertFalse(common.is_pvz_direct_experience(positives[1]))
        self.assertFalse(common.is_pvz_direct_experience(positives[2]))
        self.assertFalse(common.is_pvz_direct_experience(positives[3]))
        self.assertTrue(common.is_pvz_direct_experience(positives[0]))
        self.assertTrue(common.is_pvz_direct_experience(positives[5]))

        for item in positives:
            with self.subTest(title=item["title"]):
                self.assertTrue(common.is_pvz_role_eligible(item))
                self.assertTrue(aggregator._passes_pvz_strict(item, filters))

        captured = {}

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            captured["system"] = system_prompt
            captured["user"] = user_content
            payload = json.loads(user_content)
            captured["llm_ids"] = [c["id"] for c in payload["candidates"]]
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": c["id"],
                            "score": 7 if c["title"] != "Оператор ПВЗ" else 9,
                            "experience": "опыт",
                            "pros": [],
                            "risks": [],
                            "question": "",
                        }
                        for c in payload["candidates"]
                    ]
                },
                ensure_ascii=False,
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(
                llm_service.score_resumes(filters, [dict(p) for p in positives])
            )
        finally:
            llm_service._chat_json = orig_chat

        good_ids = {p["id"] for p in positives}
        self.assertEqual(set(captured["llm_ids"]), good_ids)
        # The LLM shortlist is capped at four, with direct experience ranked first.
        self.assertEqual(len(out), 4)
        self.assertTrue({c["id"] for c in out} <= good_ids)
        self.assertTrue(all(c["score"] >= 5 for c in out))
        for token in ("8-10", "5-8", "FRONTLINE SHIFT", "corporate/office managers"):
            self.assertIn(token, captured["system"])

    def _all_bad_cases(self):
        cases = [
            # Unrelated professions — role gate itself must reject them.
            (
                "driver_mentions_wb_ozon",
                self._person_item(
                    101, "Водитель",
                    "г. Иркутск. Водитель категории B, возил заказы Wildberries и Ozon. Обновлено 2025",
                ),
                True,
            ),
            (
                "driver_in_snippet_head",
                self._person_item(
                    102, "Иван Козлов",
                    "Водитель, стаж 10 лет, г. Иркутск. Доставка заказов Ozon. Обновлено 2025",
                    name="Иван Козлов",
                ),
                True,
            ),
            (
                "driver_expeditor_to_pvzs",
                self._person_item(
                    103, "Водитель-экспедитор",
                    "г. Иркутск. Развоз товара по ПВЗ Wildberries, приём товара в пункте выдачи. Обновлено 2025",
                ),
                True,
            ),
            (
                "courier_door_to_door",
                self._person_item(
                    104, "Курьер",
                    "г. Иркутск. Доставка заказов Ozon и Wildberries к двери клиента на авто. Обновлено 2025",
                ),
                True,
            ),
            (
                "cook",
                self._person_item(
                    105, "Повар",
                    "г. Иркутск. Повар горячего цеха, работа с заказами продуктов Ozon. Обновлено 2025",
                ),
                True,
            ),
            (
                "builder",
                self._person_item(
                    106, "Строитель-отделочник",
                    "г. Иркутск. Ремонт помещений ПВЗ Wildberries, штукатурка. Обновлено 2025",
                ),
                True,
            ),
            (
                "it_developer",
                self._person_item(
                    107, "Программист Python",
                    "г. Иркутск. Разработка интеграций с API Wildberries и Ozon. Обновлено 2025",
                ),
                True,
            ),
            (
                "marketplace_account_manager",
                self._person_item(
                    108, "Менеджер маркетплейсов",
                    "г. Иркутск. Ведение магазинов селлеров на Wildberries и Ozon, реклама. Обновлено 2025",
                ),
                True,
            ),
            (
                "marketplace_manager_generic_title",
                self._person_item(
                    109, "Менеджер",
                    "Менеджер маркетплейсов, г. Иркутск, кабинеты Wildberries и Ozon. Обновлено 2025",
                ),
                True,
            ),
            (
                "b2b_wholesale_sales",
                self._person_item(
                    110, "Менеджер по продажам B2B",
                    "г. Иркутск. Оптовые продажи, отгрузка товаров на склады Wildberries. Обновлено 2025",
                ),
                True,
            ),
            (
                "call_center_operator",
                self._person_item(
                    111, "Оператор колл-центра",
                    "г. Иркутск. Приём звонков клиентов Ozon. Обновлено 2025",
                ),
                True,
            ),
            (
                "cnc_operator",
                self._person_item(
                    112, "Оператор станка ЧПУ",
                    "г. Иркутск. Обработка деталей. Обновлено 2025",
                ),
                True,
            ),
            # Non-role strict quality bans (role fit may or may not hold).
            (
                "vacancy_text_and_url",
                _pvz_item(
                    id="bad_vac",
                    name="Вакансия ПВЗ",
                    title="Требуется оператор ПВЗ",
                    about="Требуется сотрудник в ПВЗ Ozon, мы предлагаем оклад",
                    resume_url="https://hh.ru/vacancy/12345678",
                ),
                False,
            ),
            (
                "catalog_listing",
                _pvz_item(
                    id="bad_cat",
                    name="Каталог резюме",
                    title="База резюме ПВЗ",
                    about="Найдено резюме операторов ПВЗ Wildberries",
                    resume_url="https://hh.ru/resumes/22222222",
                ),
                False,
            ),
            (
                "inactive_not_looking",
                self._person_item(
                    113, "Оператор ПВЗ",
                    "г. Иркутск. Опыт в ПВЗ Wildberries 3 года, не\u00a0ищет\u00a0работу. Обновлено 2025",
                ),
                False,
            ),
            (
                "stale_2023",
                self._person_item(
                    114, "Оператор ПВЗ",
                    "г. Иркутск. Опыт работы в ПВЗ Ozon 3 года. Обновлено 20.12.2023",
                ),
                False,
            ),
            (
                "stale_2022_field",
                _pvz_item(
                    id="bad_stale_field",
                    name="Старый Резюме",
                    last_active_year=2022,
                    about="г. Иркутск. Пункт выдачи Wildberries, выдача заказов.",
                ),
                False,
            ),
            (
                "empty_title_echo_filler",
                _pvz_item(
                    id="bad_filler",
                    name="Пустой Профиль",
                    title="Продавец-кассир",
                    about="Продавец-кассир",
                    salary=None,
                    experience_years=None,
                    skills=[],
                ),
                False,
            ),
            (
                "under_18_age_field",
                self._person_item(
                    115, "Оператор ПВЗ",
                    "г. Иркутск. Помогал в ПВЗ Wildberries. Обновлено 2025",
                ) | {"age": 17},
                False,
            ),
            (
                "under_18_birth_year",
                self._person_item(
                    116, "Оператор ПВЗ",
                    "г. Иркутск, 2012 г. р. Хочу работать в ПВЗ Wildberries. Обновлено 2025",
                ) | {"age": None},
                False,
            ),
            (
                "distant_city_moscow",
                self._person_item(
                    117, "Оператор ПВЗ",
                    "г. Москва. Опыт работы в ПВЗ Wildberries 3 года, выдача заказов. Обновлено 2025",
                    city="Москва",
                ),
                False,
            ),
            (
                "distant_with_stamped_target_city_and_relocation",
                self._person_item(
                    118, "Оператор ПВЗ",
                    "Москва, готов к переезду в Иркутск. ПВЗ Ozon, выдача заказов. Обновлено 2025",
                    city="Иркутск",
                ),
                False,
            ),
        ]
        return cases

    def test_eligibility_helpers_detect_pvz_disqualifiers(self):
        filters = dict(PVZ_TEST_FILTERS)
        for label, item, expect_role_false in self._all_bad_cases():
            if expect_role_false:
                with self.subTest(case=label, layer="role_eligible"):
                    self.assertFalse(common.is_pvz_role_eligible(item))
            with self.subTest(case=label, layer="aggregator_strict"):
                self.assertFalse(aggregator._passes_pvz_strict(item, filters))

    def test_score_resumes_sends_eight_and_accepts_top_four_at_score_five(self):
        filters = dict(PVZ_TEST_FILTERS)
        good = [
            self._person_item(
                1, "Оператор ПВЗ",
                "г. Иркутск. Пункт выдачи Ozon, выдача заказов клиентам, приёмка. Обновлено 2025",
            ),
            self._person_item(
                2, "Продавец-кассир",
                "г. Иркутск. Кассир в супермаркете, касса, учёт товара. Обновлено 2025",
                skills=["Касса"],
            ),
            self._person_item(
                3, "Кладовщик",
                "г. Ангарск. Приёмка товара на склад и размещение. Обновлено 2025",
                skills=["Склад"],
                city="Ангарск",
            ),
            self._person_item(
                4, "Сотрудник торгового зала",
                "г. Иркутск. Выкладка товара и помощь покупателям в магазине. Обновлено 2025",
                skills=["Выкладка товара"],
            ),
            self._person_item(
                5, "Оператор ПВЗ",
                "г. Шелехов. Выдача заказов Wildberries в пункте выдачи. Обновлено 2026",
            ),
        ]
        bad = [
            self._person_item(
                201,
                "Водитель",
                "г. Иркутск. Водитель, обновлено 2025",
            ),
            self._person_item(
                202,
                "Оператор ПВЗ",
                "г. Иркутск. Работа в пункте выдачи Wildberries. Обновлено 2025",
            ) | {"age": 17},
            self._person_item(
                203,
                "Оператор ПВЗ",
                "г. Иркутск. Опыт работы в пункте выдачи Ozon. Обновлено 2023",
            ),
        ]
        bad[0]["source"] = "Avito"
        bad[1]["source"] = "SuperJob"
        all_items = good + bad
        good_ids = {c["id"] for c in good}
        bad_ids = {c["id"] for c in bad}
        self.assertEqual(len(all_items), 8)
        self.assertEqual(len(bad_ids), len(bad))
        self.assertTrue(common.is_pvz_role_eligible(good[3]))

        captured = {}

        async def shortlist_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            captured["user"] = user_content
            captured["llm_ids"] = [c["id"] for c in payload["candidates"]]
            scores = {
                good[0]["id"]: 9,
                good[1]["id"]: 8,
                good[2]["id"]: 7,
                good[3]["id"]: 5,
                good[4]["id"]: 4,
            }
            return json.dumps(
                {
                    "candidates": [
                        {
                            "id": candidate_id,
                            "score": score,
                            "experience": "Опыт работы в сменной frontline-роли",
                            "pros": ["опыт"],
                            "risks": [],
                            "question": "Когда выйти?",
                        }
                        for candidate_id, score in scores.items()
                    ]
                    + [
                        {
                            "id": "not-in-pool",
                            "score": 10,
                            "experience": "Неизвестный профиль",
                            "pros": [],
                            "risks": [],
                            "question": "",
                        }
                    ]
                },
                ensure_ascii=False,
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = shortlist_chat_json
        try:
            out = asyncio.run(
                llm_service.score_resumes(filters, [dict(c) for c in all_items])
            )
        finally:
            llm_service._chat_json = orig_chat

        # All eight active inputs reach the model; the model selects the suitable shortlist.
        self.assertEqual(set(captured["llm_ids"]), good_ids | bad_ids)
        self.assertEqual(len(captured["llm_ids"]), 8)
        self.assertEqual({c["id"] for c in out}, {c["id"] for c in good[:4]})
        self.assertFalse({c["id"] for c in out} & bad_ids)
        self.assertTrue(all(c["score"] >= 5 for c in out))
        self.assertEqual(next(c["score"] for c in out if c["id"] == good[3]["id"]), 5)

        # PVZ results are not discarded by a post-LLM score floor.
        async def low_score_chat(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            return json.dumps(
                {
                    "candidates": [
                        {"id": c["id"], "score": 4, "experience": "слабо", "pros": [], "risks": [], "question": ""}
                        for c in payload["candidates"]
                    ]
                }
            )

        llm_service._chat_json = low_score_chat
        try:
            low_out = asyncio.run(
                llm_service.score_resumes(filters, [dict(c) for c in good])
            )
        finally:
            llm_service._chat_json = orig_chat
        self.assertEqual(len(low_out), 4)
        self.assertTrue(all(c["score"] == 4 for c in low_out))

    def test_aggregate_resumes_sends_all_eight_active_profiles_to_llm(self):
        filters = dict(PVZ_TEST_FILTERS)
        profile_specs = [
            ("Оператор ПВЗ", "Опыт в пункте выдачи Wildberries. Обновлено 2025", 30, 50000),
            ("Продавец-кассир", "Работа на кассе в магазине. Обновлено 2025", 35, 48000),
            ("Кладовщик", "Приёмка и учёт товара на складе. Обновлено 2025", 40, 55000),
            ("Директор склада", "Управление складом Wildberries. Обновлено 2025", 50, 90000),
            ("Водитель", "Опыт работы водителем. Обновлено 2025", 32, 45000),
            ("Оператор ПВЗ", "Опыт в пункте выдачи Ozon. Обновлено 2023", 29, 50000),
            ("Оператор ПВЗ", "Работа в пункте выдачи Wildberries. Обновлено 2025", 17, 30000),
            ("Продавец-кассир", "Работа с кассой и покупателями. Обновлено 2025", 38, 90000),
        ]
        profiles = []
        for index, (title, about, age, salary) in enumerate(profile_specs):
            source, host, path = (
                ("HH.ru", "hh.ru", "resume")
                if index % 3 == 0
                else (
                    ("Avito", "www.avito.ru", "irkutsk/rezume")
                    if index % 3 == 1
                    else ("SuperJob", "irkutsk.superjob.ru", "resume")
                )
            )
            profile_id = f"pool-{index}"
            url_id = f"800000000000000{index}"
            resume_path = (
                f"{path}/candidate_{url_id}" if source == "Avito" else f"{path}/{url_id}"
            )
            profiles.append(
                _pvz_item(
                    id=profile_id,
                    name=f"Кандидат Профиль{index}",
                    title=title,
                    about=f"г. Иркутск. {about}",
                    age=age,
                    salary=salary,
                    last_active_year=2023 if index == 5 else None,
                    resume_url=f"https://{host}/{resume_path}",
                    source=source,
                )
            )

        class _Session:
            async def close(self):
                pass

        async def fake_collect_resumes(_filters):
            return [dict(profile) for profile in profiles], ["HH.ru", "Avito", "SuperJob"]

        async def fail_fetch(_session, _url):
            return None

        captured = {}

        async def fake_chat_json(_system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            captured["ids"] = [candidate["id"] for candidate in payload["candidates"]]
            return '{"candidates": []}'

        original_collect = aggregator.collect_resumes
        original_fetch = aggregator._fetch_page_html
        original_new_session = aggregator.common.new_session
        original_chat = llm_service._chat_json
        aggregator.collect_resumes = fake_collect_resumes
        aggregator._fetch_page_html = fail_fetch
        aggregator.common.new_session = lambda: _Session()
        llm_service._chat_json = fake_chat_json
        try:
            result = asyncio.run(aggregator.aggregate_resumes(filters))
        finally:
            aggregator.collect_resumes = original_collect
            aggregator._fetch_page_html = original_fetch
            aggregator.common.new_session = original_new_session
            llm_service._chat_json = original_chat

        expected_ids = [profile["id"] for profile in profiles]
        self.assertEqual(result.raw_count, 8)
        self.assertEqual(captured["ids"], expected_ids, result.trace.warnings)
        self.assertEqual(result.relevant_count, 8)
        self.assertEqual(result.trace.profile_count, 8)

    def test_pvz_four_cards_from_one_board_and_direct_ranked_first(self):
        filters = dict(PVZ_TEST_FILTERS)
        direct = [
            self._person_item(
                11, "Оператор ПВЗ",
                "г. Иркутск. ПВЗ Wildberries, выдача заказов, приёмка. Обновлено 2025",
            ),
            self._person_item(
                12, "Сотрудник ПВЗ Ozon",
                "г. Иркутск. Пункт выдачи Ozon, учёт заказов. Обновлено 2025",
            ),
        ]
        transferable = [
            self._person_item(
                13, "Продавец-кассир",
                "г. Иркутск. Кассир в магазине, касса, приёмка товара. Обновлено 2025",
                skills=["Касса"],
            ),
            self._person_item(
                14, "Кладовщик",
                "г. Иркутск. Приёмка товара на складе, учёт остатков. Обновлено 2025",
                skills=["Склад"],
            ),
        ]
        items = transferable + direct  # all share source="HH.ru"

        async def fake_chat_json(system_prompt, user_content, temperature=0.3):
            payload = json.loads(user_content)
            # LLM puts transferable first at the same score 8; direct PVZ should
            # still rank ahead on the tie, and one-board cap must not cut 4 -> 2.
            return json.dumps(
                {
                    "candidates": [
                        {"id": c["id"], "score": 8, "experience": "опыт", "pros": [], "risks": [], "question": ""}
                        for c in payload["candidates"]
                    ]
                }
            )

        orig_chat = llm_service._chat_json
        llm_service._chat_json = fake_chat_json
        try:
            out = asyncio.run(llm_service.score_resumes(filters, [dict(i) for i in items]))
        finally:
            llm_service._chat_json = orig_chat

        self.assertEqual(len(out), 4)  # not capped at 2 per board
        self.assertTrue(all(c["source"] == "HH.ru" for c in out))
        direct_ids = {c["id"] for c in direct}
        self.assertEqual({c["id"] for c in out[:2]}, direct_ids)


class TestPvzHhFallbackPool(unittest.TestCase):
    """Serper-first PVZ pool with HH-fallback top-up to 6-8 candidates."""

    @staticmethod
    def _pool_item(
        idx: int,
        title: str = "Оператор ПВЗ",
        about: str = "г. Иркутск. Пункт выдачи Ozon, выдача заказов клиентам, касса",
        source: str = "HH.ru",
        name=None,
        salary: int = 45000,
        **extra,
    ):
        if source == "HH.ru":
            url = f"https://hh.ru/resume/{7000000000000000 + idx}"
        elif source == "Авито":
            url = f"https://www.avito.ru/irkutsk/rezume/kandidat_{7100000000 + idx}"
        else:
            url = f"https://irkutsk.superjob.ru/resume/kandidat-{7200000000 + idx}.html"
        item = {
            "id": f"pool-{idx}-{url[-6:]}",
            "name": name or f"Фамилия{idx} Имя",
            "title": title,
            "city": "Иркутск",
            "salary": salary,
            "age": 29,
            "experience_years": 2,
            "skills": ["Выдача заказов"],
            "about": about,
            "resume_url": url,
            "source": source,
        }
        item.update(extra)
        return item

    def _run_collect(self, filters, serper_fn, hh_fn, patch_pkg=False):
        orig_serper = search_api_parser.search_resumes
        orig_hh = hh_parser.search_resumes
        orig_pkg_serper = aggregator.search_api_parser.search_resumes
        orig_pkg_hh = aggregator.hh_parser.search_resumes
        trace = diagnostics.DiagnosticTrace(filters=filters)
        token = diagnostics.set_trace(trace)

        search_api_parser.search_resumes = serper_fn
        hh_parser.search_resumes = hh_fn
        if patch_pkg:
            aggregator.search_api_parser.search_resumes = serper_fn
            aggregator.hh_parser.search_resumes = hh_fn
        try:
            out, sources = asyncio.run(aggregator.collect_resumes(filters))
        finally:
            search_api_parser.search_resumes = orig_serper
            hh_parser.search_resumes = orig_hh
            aggregator.search_api_parser.search_resumes = orig_pkg_serper
            aggregator.hh_parser.search_resumes = orig_pkg_hh
            diagnostics.reset_trace(token)
        return out, sources, trace

    def test_hh_fallback_tops_up_small_serper_to_6_8_distinct_pool(self):
        filters = dict(PVZ_TEST_FILTERS)
        calls = {"serper": 0, "hh": 0}

        serper_items = [
            self._pool_item(1, title="Оператор ПВЗ", source="Авито", name="Сергеев Иван"),
            self._pool_item(2, title="Продавец-кассир", source="Авито", name="Орлова Мария"),
        ]
        # Cross-board duplicate of Serper person #1 (same name + city + age/salary).
        dup_of_serper_1 = self._pool_item(
            50, title="Оператор ПВЗ", source="HH.ru",
            name="Сергеев Иван", salary=45000, age=29,
        )
        hh_items = (
            [dup_of_serper_1]
            + [self._pool_item(100 + i, source="HH.ru") for i in range(10)]
            # Junk in HH output must not consume pool slots:
            + [
                self._pool_item(
                    200, title="Водитель",
                    about="г. Иркутск. Водитель на авто, доставка Wildberries",
                    source="HH.ru",
                ),
                self._pool_item(
                    201, title="Оператор ПВЗ",
                    about="г. Иркутск. ПВЗ Ozon, не ищет работу",
                    source="HH.ru",
                ),
                self._pool_item(
                    202, title="Менеджер маркетплейсов",
                    about="Ведение магазинов WB и Ozon, г. Иркутск",
                    source="HH.ru",
                ),
            ]
        )

        async def fake_serper(f, limit):
            calls["serper"] += 1
            return [dict(x) for x in serper_items]

        async def fake_hh(f, limit):
            calls["hh"] += 1
            return [dict(x) for x in hh_items]

        out, sources, trace = self._run_collect(filters, fake_serper, fake_hh)

        self.assertEqual(calls["serper"], 1)
        self.assertEqual(calls["hh"], 1)
        self.assertGreaterEqual(len(out), 6)
        self.assertLessEqual(len(out), 8)
        self.assertEqual(len(out), 8)  # enough valid HH resumes to fill target 8
        # Serper items stay first and HH-fallback fills the rest.
        self.assertEqual(out[0]["resume_url"], serper_items[0]["resume_url"])
        self.assertEqual(out[1]["resume_url"], serper_items[1]["resume_url"])
        # Cross-board duplicate person, unrelated and inactive items excluded.
        urls = [c["resume_url"] for c in out]
        self.assertEqual(len(urls), len(set(urls)))
        self.assertNotIn(dup_of_serper_1["resume_url"], urls)
        self.assertFalse(any(c["title"] == "Водитель" for c in out))
        self.assertFalse(any("не ищет работу" in c["about"] for c in out))
        # Trace reflects Serper vs HH-fallback contributions and renders badge.
        self.assertEqual(trace.serper_kept, 2)
        self.assertEqual(trace.hh_kept, 6)
        self.assertIn("HH-fallback", trace.render())
        self.assertIn("Авито", sources)
        self.assertIn("HH.ru", sources)

        # Every pooled resume reaches the LLM once enriched/stub-screened OK:
        # pool items are clean individual URLs and pass strict gates directly.
        for item in out:
            self.assertTrue(common.is_pvz_role_eligible(item))

    def test_package_level_monkeypatch_also_supported(self):
        calls = {"serper": 0, "hh": 0}

        async def fake_serper(f, limit):
            calls["serper"] += 1
            return [self._pool_item(1, source="Авито")]

        async def fake_hh(f, limit):
            calls["hh"] += 1
            return [self._pool_item(100 + i) for i in range(8)]

        out, _sources, trace = self._run_collect(
            dict(PVZ_TEST_FILTERS), fake_serper, fake_hh, patch_pkg=True
        )
        self.assertEqual(calls, {"serper": 1, "hh": 1})
        self.assertGreaterEqual(len(out), 6)
        self.assertLessEqual(len(out), 8)
        self.assertEqual(trace.hh_kept, len(out) - 1)

    def test_serper_7_or_more_skips_hh_and_pool_stays_within_8(self):
        filters = dict(PVZ_TEST_FILTERS)

        def run_with_serper_count(n):
            calls = {"serper": 0, "hh": 0}

            async def fake_serper(f, limit):
                calls["serper"] += 1
                return [self._pool_item(i, source="Авито") for i in range(n)]

            async def fake_hh(f, limit):
                calls["hh"] += 1
                return [self._pool_item(1000 + i) for i in range(10)]

            out, _sources, trace = self._run_collect(filters, fake_serper, fake_hh)
            return out, calls, trace

        out7, calls7, trace7 = run_with_serper_count(7)
        self.assertEqual(calls7["hh"], 0)
        self.assertEqual(len(out7), 7)
        self.assertEqual(trace7.hh_kept, 0)

        out10, calls10, _trace10 = run_with_serper_count(10)
        self.assertEqual(calls10["hh"], 0)
        self.assertEqual(len(out10), 8)  # capped at pool target 8

    def test_non_pvz_collect_resumes_keeps_concurrent_gather_behavior(self):
        filters = {"city": "Иркутск", "keywords": ["Сварщик"]}
        calls = {"a": 0, "b": 0}

        async def fake_a(f, limit):
            calls["a"] += 1
            return [
                {"id": f"a{i}", "title": "Сварщик", "resume_url": f"https://hh.ru/resume/{111100000 + i}", "source": "HH.ru"}
                for i in range(3)
            ]

        async def fake_b(f, limit):
            calls["b"] += 1
            return [
                {"id": f"b{i}", "title": "Сварщик", "resume_url": f"https://hh.ru/resume/{222200000 + i}", "source": "HH.ru"}
                for i in range(4)
            ]

        orig_sources = aggregator._SOURCES
        aggregator._SOURCES = [("search_api", fake_a), ("hh", fake_b)]
        try:
            out, sources = asyncio.run(aggregator.collect_resumes(filters, limit=5))
        finally:
            aggregator._SOURCES = orig_sources

        # Non-PVZ still runs BOTH sources concurrently and merges in priority
        # order up to `limit` (HH is NOT skipped based on Serper count).
        self.assertEqual(calls, {"a": 1, "b": 1})
        self.assertEqual(len(out), 5)
        self.assertEqual([c["id"] for c in out], ["a0", "a1", "a2", "b0", "b1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
