"""Tests for the strictly scoped PVZ search enhancement.

Covers:
  1. ``is_pvz_role`` case-insensitive detection (ПВЗ, WB/Wildberries, Ozon/Озон,
     Яндекс Маркет) and non-PVZ roles returning False.
  2. Query synonym expansion ONLY for PVZ roles (Serper ``build_queries`` and
     ``common.search_phrases``), while non-PVZ queries stay byte-identical.
  3. Relaxed title-only matching for PVZ roles:
     - HH direct requests search name+description instead of only ``name``;
     - PVZ snippet/body mentions (incl. "Продавец-кассир", "Администратор",
       "Менеджер по работе с клиентами") survive failed HTML enrichment;
     - LLM scoring receives PVZ snippet/body matching instructions and accepts
       such candidates, while non-PVZ prompts are unchanged.
  4. Strict catalog/unique-ID/vacancy URL guards stay intact for PVZ searches.

Runs with ``unittest`` (or pytest). Missing third-party packages (bs4, aiohttp,
openai, dotenv) are stubbed in ``sys.modules`` only when not installed locally.
"""

import asyncio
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
    def test_serper_queries_expand_only_for_pvz(self):
        queries = search_api_parser.build_queries(
            {"city": "Иркутск", "keywords": ["ПВЗ"]}
        )
        self.assertEqual(len(queries), 4)
        self.assertEqual([n for _q, n in queries], [25, 25, 25, 25])
        for q, _n in queries:
            for syn in PVZ_REQUIRED_SYNONYMS:
                self.assertIn(syn, q)
            self.assertIn(" OR ", q)
            self.assertIn("Иркутск", q)
            self.assertIn("резюме", q)
            self.assertNotIn("site:", q)
            self.assertNotIn("-inurl:", q)

    def test_serper_queries_expand_for_wb_and_market_keywords(self):
        for role in ("WB", "Ozon", "Яндекс Маркет", "Wildberries"):
            with self.subTest(role=role):
                qs = [q for q, _n in search_api_parser.build_queries(
                    {"city": "Красноярск", "keywords": [role]}
                )]
                self.assertTrue(qs)
                for q in qs:
                    for syn in PVZ_REQUIRED_SYNONYMS:
                        self.assertIn(syn, q)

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
        self.assertTrue(pvz_phrases)
        self.assertIn(" OR ", pvz_phrases[0])
        for syn in PVZ_REQUIRED_SYNONYMS:
            self.assertIn(syn, pvz_phrases[0])

        self.assertEqual(
            common.search_phrases(
                {"city": "Иркутск", "keywords": ["сварщик"]}, limit=2
            ),
            ["сварщик"],
        )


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
        for kind, params in pvz_calls:
            self.assertEqual(params.get("order_by"), "publication_time")
            self.assertTrue(params.get("text"))
            self.assertIn("ПВЗ", params["text"])
            if kind == "api":
                # Official HH API triad relaxing field scope to everywhere.
                self.assertEqual(params.get("text.field"), "everywhere")
                self.assertEqual(params.get("text.logic"), "all")
                self.assertEqual(params.get("text.period"), "all_time")
            else:
                sf = params.get("search_field")
                self.assertNotEqual(sf, "name")
                self.assertIn("name", sf)
                self.assertIn("description", sf)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
