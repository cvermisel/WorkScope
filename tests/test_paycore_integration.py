"""Focused tests for WorkScope's PayCore payment integration."""

import asyncio
import hashlib
import hmac
import sys
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace


def _stub_missing_dependencies():
    try:
        import bs4  # noqa: F401
    except ImportError:
        module = types.ModuleType("bs4")

        class BeautifulSoup:
            def __init__(self, *args, **kwargs):
                pass

            def select(self, *args, **kwargs):
                return []

        module.BeautifulSoup = BeautifulSoup
        sys.modules["bs4"] = module

    try:
        import openai  # noqa: F401
    except ImportError:
        module = types.ModuleType("openai")

        class AsyncOpenAI:
            def __init__(self, *args, **kwargs):
                pass

        module.AsyncOpenAI = AsyncOpenAI
        sys.modules["openai"] = module

    try:
        import dotenv  # noqa: F401
    except ImportError:
        module = types.ModuleType("dotenv")
        module.load_dotenv = lambda *args, **kwargs: False
        sys.modules["dotenv"] = module


_stub_missing_dependencies()

from payments import paycore_client  # noqa: E402
import handlers  # noqa: E402
import main  # noqa: E402


def test_create_invoice_sends_paycore_contract(monkeypatch):
    calls = {}

    class _Response:
        status = 201

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def json(self, content_type=None):
            return {
                "invoice_id": "inv-123",
                "exact_amount": "199.50",
                "pay_url": "https://pay.example/inv-123",
            }

    class _Session:
        def __init__(self, timeout):
            calls["timeout"] = timeout.total

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        def post(self, url, headers, json):
            calls.update(url=url, headers=headers, payload=json)
            return _Response()

    monkeypatch.setattr(paycore_client, "PAYCORE_API_URL", "https://paycore.test")
    monkeypatch.setattr(paycore_client, "PAYCORE_API_KEY", "test-key")
    monkeypatch.setattr(paycore_client, "PUBLIC_BASE_URL", "https://bot.test")
    monkeypatch.setattr(paycore_client.aiohttp, "ClientSession", _Session)

    invoice = asyncio.run(paycore_client.create_invoice(12345))

    assert calls["url"] == "https://paycore.test/api/v1/invoices"
    assert calls["timeout"] == 45
    assert calls["headers"] == {"X-Api-Key": "test-key"}
    assert calls["payload"] == {
        "project_name": "WorkScope",
        "external_user_id": "12345",
        "title": "Подписка WorkScope Pro (30 дней)",
        "base_amount": 199,
        "webhook_url": "https://bot.test/webhook/paycore",
    }
    assert invoice.invoice_id == "inv-123"
    assert invoice.exact_amount == "199.50"
    assert invoice.pay_url == "https://pay.example/inv-123"


def test_paycore_webhook_verifies_signature_and_notifies_user(monkeypatch):
    body = (
        b'{"invoice_id":"inv-456","external_user_id":"2468",'
        b'"exact_amount":"199.50"}'
    )
    key = "webhook-test-key"
    signature = hmac.new(key.encode(), body, hashlib.sha256).hexdigest()
    notifications = []

    class _Bot:
        async def send_message(self, user_id, text):
            notifications.append((user_id, text))

    class _Request:
        headers = {"X-PayCore-Signature": signature}
        app = {"bot": _Bot()}

        async def read(self):
            return body

    async def activate(invoice_id, user_id):
        assert invoice_id == "inv-456"
        assert user_id == 2468
        return user_id

    monkeypatch.setattr(main, "PAYCORE_API_KEY", key)
    monkeypatch.setattr(main, "process_paycore_invoice", activate)
    response = asyncio.run(main.paycore_webhook_handler(_Request()))

    assert response.status == 200
    assert notifications == [
        (
            2468,
            "🎉 Оплата 199.50 ₽ по счёту №inv-456 получена! "
            "Подписка WorkScope Pro активирована на 30 дней.",
        )
    ]


def test_paycore_webhook_rejects_invalid_signature(monkeypatch):
    class _Request:
        headers = {"X-PayCore-Signature": "invalid"}
        app = {}

        async def read(self):
            return b'{"invoice_id":"inv-456"}'

    monkeypatch.setattr(main, "PAYCORE_API_KEY", "webhook-test-key")
    response = asyncio.run(main.paycore_webhook_handler(_Request()))

    assert response.status == 403


def test_payment_button_replaces_status_with_webapp_invoice_card(monkeypatch):
    messages = []

    class _StatusMessage:
        async def edit_text(self, text, **kwargs):
            messages.append(("edit", text, kwargs))

    class _Message:
        async def answer(self, text):
            messages.append(("answer", text))
            return _StatusMessage()

    class _Callback:
        from_user = SimpleNamespace(id=9876)
        message = _Message()

        async def answer(self):
            messages.append(("callback_answer",))

    async def create_invoice(user_id):
        assert user_id == 9876
        return paycore_client.PayCoreInvoice(
            invoice_id="invoice-9876",
            exact_amount="199.50",
            pay_url="https://pay.example/invoice-9876",
        )

    monkeypatch.setattr(paycore_client, "create_invoice", create_invoice)

    asyncio.run(handlers.cb_payment_sbp(_Callback()))

    assert ("answer", "⏳ Формируем счёт на оплату...") in messages
    edit = next(entry for entry in messages if entry[0] == "edit")
    button = edit[2]["reply_markup"].inline_keyboard[0][0]
    assert button.text == "💳 Перейти к оплате (199.50 ₽)"
    assert button.web_app.url == "https://pay.example/invoice-9876"


def test_duplicate_invoice_does_not_double_credit_and_stacks_days(monkeypatch):
    invoice_rows = {}
    now = datetime.now(timezone.utc)
    initial_until = now + timedelta(days=7)
    user_sub_until = {2468: initial_until}

    class _Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def execute(self, query, invoice_id, user_id, amount):
            invoice_rows.setdefault(
                invoice_id,
                {"user_id": user_id, "amount": amount, "status": "pending"},
            )

    class _Pool:
        def acquire(self):
            return _Connection()

    async def get_or_create_user(user_id, username):
        return ({"user_id": user_id}, False)

    async def get_order(invoice_id):
        return invoice_rows.get(invoice_id)

    async def mark_order_paid(invoice_id):
        order = invoice_rows[invoice_id]
        if order["status"] != "pending":
            return None
        order["status"] = "paid"
        user_id = order["user_id"]
        user_sub_until[user_id] = max(user_sub_until[user_id], now) + timedelta(days=30)
        return user_id

    monkeypatch.setattr(main.db, "get_or_create_user", get_or_create_user)
    monkeypatch.setattr(main.db, "get_pool", lambda: _Pool())
    monkeypatch.setattr(main.db, "get_order", get_order)
    monkeypatch.setattr(main.db, "mark_order_paid", mark_order_paid)

    first = asyncio.run(main.process_paycore_invoice("inv-789", 2468))
    after_first = user_sub_until[2468]
    duplicate = asyncio.run(main.process_paycore_invoice("inv-789", 2468))

    assert first == 2468
    assert duplicate is None
    assert after_first == initial_until + timedelta(days=30)
    assert user_sub_until[2468] == after_first
