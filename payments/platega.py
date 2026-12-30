"""Platega.io SBP payment client (api.payplatform.cc).

Implements the two endpoints used by WorkScope:
  * POST /transaction/process  - create an SBP QR payment (paymentMethod=2);
  * GET  /transaction/{id}     - poll a transaction status as a webhook fallback.

The generated ``order_id`` is passed as the ``payload`` field so the CONFIRMED
webhook can map a payment back to the exact pending order idempotently.
"""

import hmac
import logging
import os
from typing import Any, Mapping, Optional

import aiohttp

from config import (
    PLATEGA_API_BASE_URL,
    PLATEGA_MERCHANT_ID,
    PLATEGA_SECRET_KEY,
    PLATEGA_SBP_METHOD,
    SUBSCRIPTION_DAYS,
    SUBSCRIPTION_PRICE_RUB,
)

logger = logging.getLogger(__name__)


class PlategaError(RuntimeError):
    """Raised when Platega cannot create or resolve a payment."""


def _merchant_id() -> str:
    return os.getenv("PLATEGA_MERCHANT_ID", "").strip() or PLATEGA_MERCHANT_ID


def _secret_key() -> str:
    return os.getenv("PLATEGA_SECRET_KEY", "").strip() or PLATEGA_SECRET_KEY


def is_configured() -> bool:
    """True when both merchant credentials are available."""
    return bool(_merchant_id() and _secret_key())


def verify_webhook_headers(headers: Mapping[str, str]) -> bool:
    """Verify X-MerchantId and X-Secret on an incoming Platega webhook."""
    merchant_id, secret = _merchant_id(), _secret_key()
    if not (merchant_id and secret):
        return False
    got_merchant = headers.get("X-MerchantId") or headers.get("x-merchantid") or ""
    got_secret = headers.get("X-Secret") or headers.get("x-secret") or ""
    return hmac.compare_digest(got_merchant, merchant_id) and hmac.compare_digest(
        got_secret, secret
    )


def _headers() -> dict[str, str]:
    return {
        "X-MerchantId": _merchant_id(),
        "X-Secret": _secret_key(),
        "Content-Type": "application/json",
    }


async def create_sbp_payment(
    order_id: str,
    user_id: int,
    amount: int = SUBSCRIPTION_PRICE_RUB,
    username: Optional[str] = None,
) -> dict[str, str]:
    """Create an SBP payment and return ``{redirect, transaction_id}``."""
    if not is_configured():
        raise PlategaError("Platega credentials are not configured.")

    payload: dict[str, Any] = {
        "paymentMethod": PLATEGA_SBP_METHOD,
        "paymentDetails": {"amount": int(amount), "currency": "RUB"},
        "description": f"WorkScope: подписка на {SUBSCRIPTION_DAYS} дней",
        "payload": order_id,
        "metadata": {
            "userId": str(user_id),
            "userName": username or "",
            # Platega recommends <telegram_id>@telegram.org for Telegram shops.
            "user_email": f"{user_id}@telegram.org",
        },
    }
    timeout = aiohttp.ClientTimeout(total=20)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            f"{PLATEGA_API_BASE_URL}/transaction/process",
            headers=_headers(),
            json=payload,
        ) as response:
            data = await response.json(content_type=None)
            if response.status >= 400 or not isinstance(data, dict):
                logger.warning(
                    "Platega create payment failed (%s): %s", response.status, data
                )
                raise PlategaError("Платёжный сервис отклонил создание платежа.")
            redirect = str(data.get("redirect") or "")
            tx_id = str(data.get("transactionId") or "")
            if not redirect:
                raise PlategaError("Платёжный сервис не вернул ссылку на оплату.")
            return {"redirect": redirect, "transaction_id": tx_id}


async def get_transaction_status(tx_id: str) -> str:
    """Poll GET /transaction/{id}; returns an uppercase status or '' on failure."""
    if not is_configured() or not tx_id:
        return ""
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            f"{PLATEGA_API_BASE_URL}/transaction/{tx_id}",
            headers=_headers(),
        ) as response:
            if response.status >= 400:
                logger.warning(
                    "Platega status check failed (%s) for tx %s",
                    response.status,
                    tx_id,
                )
                return ""
            data = await response.json(content_type=None)
            return str((data or {}).get("status") or "").upper()
