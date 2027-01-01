"""Client for the standalone PayCore payment service."""

import asyncio
import logging
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from urllib.parse import urlparse

import aiohttp

from config import PAYCORE_API_KEY, PAYCORE_API_URL, PUBLIC_BASE_URL

logger = logging.getLogger(__name__)


class PayCoreError(RuntimeError):
    """Raised when PayCore cannot warm up or create an invoice."""


@dataclass(frozen=True)
class PayCoreInvoice:
    invoice_id: str
    exact_amount: str
    pay_url: str


async def warmup_paycore() -> None:
    """Ping PayCore without delaying the user-facing subscription screen."""
    if not PAYCORE_API_URL:
        return
    timeout = aiohttp.ClientTimeout(total=5)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{PAYCORE_API_URL}/"):
                pass
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        logger.debug("PayCore warmup failed: %s", exc)


async def create_invoice(user_id: int) -> PayCoreInvoice:
    """Create a 30-day WorkScope subscription invoice."""
    if not PAYCORE_API_URL or not PAYCORE_API_KEY:
        raise PayCoreError("PayCore URL or API key is not configured.")
    if not PUBLIC_BASE_URL:
        raise PayCoreError("Public webhook base URL is not configured.")

    payload = {
        "project_name": "WorkScope",
        "external_user_id": str(user_id),
        "title": "Подписка WorkScope Pro (30 дней)",
        "base_amount": 199,
        "webhook_url": f"{PUBLIC_BASE_URL}/webhook/paycore",
    }
    timeout = aiohttp.ClientTimeout(total=45)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{PAYCORE_API_URL}/api/v1/invoices",
                headers={"X-Api-Key": PAYCORE_API_KEY},
                json=payload,
            ) as response:
                data = await response.json(content_type=None)
                if response.status >= 400:
                    raise PayCoreError(
                        f"PayCore invoice request failed ({response.status})."
                    )
    except PayCoreError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        raise PayCoreError("Could not create a PayCore invoice.") from exc

    if not isinstance(data, dict):
        raise PayCoreError("PayCore returned an invalid invoice response.")

    invoice_id = str(data.get("invoice_id") or "").strip()
    exact_amount_raw = data.get("exact_amount")
    pay_url = str(data.get("pay_url") or "").strip()
    try:
        amount = Decimal(str(exact_amount_raw))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PayCoreError("PayCore returned an invalid invoice amount.") from exc

    parsed_url = urlparse(pay_url)
    if (
        not invoice_id
        or not amount.is_finite()
        or amount <= 0
        or parsed_url.scheme != "https"
        or not parsed_url.netloc
    ):
        raise PayCoreError("PayCore returned incomplete invoice details.")

    return PayCoreInvoice(
        invoice_id=invoice_id,
        exact_amount=str(exact_amount_raw),
        pay_url=pay_url,
    )
