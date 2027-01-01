"""WorkScope bot entry point.

Runs three coroutines concurrently:
  * an aiohttp web server exposing ``GET /health`` (Render port-binding check)
    and ``POST /webhook/paycore`` (idempotent payment webhook);
  * the aiogram long-polling loop;
  * a daily scheduler for auto-radars and renewal reminders at 10:00 MSK.

All are launched through ``asyncio.gather`` so the web service stays up while
the bot handles updates.
"""

import asyncio
import hashlib
import hmac
import json
import logging
from decimal import Decimal, InvalidOperation
from datetime import datetime, timedelta, timezone
from html import escape

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand
from aiohttp import web

import db
import handlers
from config import (
    AUTO_RADAR_HOUR_UTC,
    BOT_TOKEN,
    PAYCORE_API_KEY,
    PORT,
    SUBSCRIPTION_PRICE_RUB,
)
from handlers import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("workscope.main")


async def health_handler(request: web.Request) -> web.Response:
    """Liveness probe endpoint used by the platform."""
    return web.Response(text="OK", status=200)


async def process_paycore_invoice(invoice_id: str, user_id: int) -> int | None:
    """Create an idempotency record, then activate the matching invoice once."""
    await db.get_or_create_user(user_id, None)
    pool = db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO payments (order_id, user_id, amount, status)
            VALUES ($1, $2, $3, 'pending')
            ON CONFLICT (order_id) DO NOTHING;
            """,
            invoice_id,
            user_id,
            SUBSCRIPTION_PRICE_RUB,
        )

    order = await db.get_order(invoice_id)
    if order is None or int(order["user_id"]) != user_id:
        raise ValueError("PayCore invoice ID is already associated with another user.")
    return await db.mark_order_paid(invoice_id)


async def paycore_webhook_handler(request: web.Request) -> web.Response:
    """Verify PayCore's signed webhook and activate its invoice idempotently."""
    raw_body = await request.read()
    if not PAYCORE_API_KEY:
        return web.Response(status=403, text="Forbidden")
    expected_signature = hmac.new(
        PAYCORE_API_KEY.encode("utf-8"), raw_body, hashlib.sha256
    ).hexdigest()
    signature = request.headers.get("X-PayCore-Signature", "")
    try:
        supplied_signature = signature.encode("ascii")
    except UnicodeEncodeError:
        return web.Response(status=403, text="Forbidden")
    if not hmac.compare_digest(expected_signature.encode("ascii"), supplied_signature):
        return web.Response(status=403, text="Forbidden")

    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return web.Response(status=400, text="Invalid JSON")
    if not isinstance(payload, dict):
        return web.Response(status=400, text="Invalid payload")

    try:
        invoice_id = str(payload.get("invoice_id") or "").strip()
        raw_user_id = payload.get("external_user_id")
        user_text = str(raw_user_id).strip()
        user_id = int(user_text) if user_text.isdigit() else 0
        raw_amount = payload.get("exact_amount")
        amount = Decimal(str(raw_amount))
        if (
            not invoice_id
            or user_id <= 0
            or isinstance(raw_amount, bool)
            or not amount.is_finite()
            or amount <= 0
        ):
            return web.Response(status=400, text="Invalid invoice payload")
    except (InvalidOperation, TypeError, ValueError):
        return web.Response(status=400, text="Invalid invoice payload")

    try:
        activated_for = await process_paycore_invoice(invoice_id, user_id)
    except Exception:  # noqa: BLE001 - return 500 so PayCore can retry DB failures
        logger.exception("PayCore webhook processing failed for invoice %s", invoice_id)
        return web.Response(status=500, text="Webhook processing failed")

    if activated_for is not None:
        try:
            await request.app["bot"].send_message(
                activated_for,
                f"🎉 Оплата {raw_amount} ₽ по счёту №{escape(invoice_id)} получена! "
                "Подписка WorkScope Pro активирована на 30 дней.",
            )
        except Exception:  # noqa: BLE001 - subscription is already active
            logger.exception(
                "Could not notify user %s about PayCore invoice %s",
                activated_for,
                invoice_id,
            )
    return web.Response(status=200, text="OK")


def run_web_server(bot: Bot) -> web.Application:
    """Build the aiohttp application with health and PayCore webhook routes."""
    app = web.Application()
    app["bot"] = bot
    app.router.add_get("/health", health_handler)
    app.router.add_post("/webhook/paycore", paycore_webhook_handler)
    return app


async def _serve_web_server(bot: Bot) -> None:
    """Serve the health and payment webhook endpoints forever (until cancelled)."""
    app = run_web_server(bot)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=PORT)
    await site.start()
    logger.info("Health & PayCore webhook server listening on 0.0.0.0:%s", PORT)

    try:
        # Block forever; gather() cancels this when polling stops.
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def _seconds_until_radar() -> float:
    """Seconds from now until the next 07:00 UTC (10:00 MSK)."""
    now = datetime.now(timezone.utc)
    target = now.replace(hour=AUTO_RADAR_HOUR_UTC, minute=0, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


async def daily_radar_scheduler(bot: Bot) -> None:
    """Run the daily auto-radar and renewal reminders at 10:00 MSK every day."""
    while True:
        delay = _seconds_until_radar()
        logger.info("Next auto-radar run in %.0f seconds (10:00 MSK).", delay)
        await asyncio.sleep(delay)
        await handlers.daily_radar_job(bot)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN is not set. Add it to your environment or .env file.")

    await db.init_db()

    bot = Bot(
        token=BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)

    # Register the persistent Telegram menu button shown next to the chat input.
    await bot.set_my_commands(
        [BotCommand(command="start", description="Открыть главное меню")]
    )

    try:
        await asyncio.gather(
            dp.start_polling(bot),
            _serve_web_server(bot),
            daily_radar_scheduler(bot),
        )
    except asyncio.CancelledError:
        logger.info("Background tasks cancelled.")
    finally:
        await db.close_db()
        await bot.session.close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Bot stopped by user.")
