"""WorkScope bot entry point.

Runs three coroutines concurrently:
  * an aiohttp web server exposing ``GET /health`` (Render port-binding check)
    and ``POST /platega/callback`` (idempotent payment webhook);
  * the aiogram long-polling loop;
  * a daily scheduler for auto-radars and renewal reminders at 10:00 MSK.

All are launched through ``asyncio.gather`` so the web service stays up while
the bot handles updates.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand
from aiohttp import web

import db
import handlers
from config import AUTO_RADAR_HOUR_UTC, BOT_TOKEN, PORT
from handlers import router
from payments import platega

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("workscope.main")


async def health_handler(request: web.Request) -> web.Response:
    """Liveness probe endpoint used by the platform."""
    return web.Response(text="OK", status=200)


async def platega_callback_handler(request: web.Request) -> web.Response:
    """Idempotently activate a subscription on a Platega CONFIRMED webhook.

    Verified with X-MerchantId / X-Secret headers. Platega expects HTTP 200 and
    ignores the response body; duplicates are safe no-ops.
    """
    if not platega.verify_webhook_headers(request.headers):
        return web.Response(status=401, text="Unauthorized")
    try:
        payload = await request.json()
    except Exception:  # noqa: BLE001 - malformed webhook must not crash the server
        return web.Response(status=400, text="Invalid JSON")
    if not isinstance(payload, dict):
        return web.Response(status=400, text="Invalid payload")

    if str(payload.get("status") or "").upper() != "CONFIRMED":
        return web.Response(status=200, text="OK")

    tx_id = str(payload.get("id") or "")
    order_id = str(payload.get("payload") or "")
    try:
        activated_for = await handlers.process_platega_confirmation(
            tx_id=tx_id,
            order_id=order_id,
            amount=payload.get("amount"),
        )
    except Exception:  # noqa: BLE001 - log and return 200 to avoid webhook storms
        logger.exception("Platega webhook processing failed for tx=%s", tx_id)
        return web.Response(status=200, text="OK")

    if activated_for is not None:
        try:
            await handlers.notify_subscription_paid(request.app["bot"], activated_for)
        except Exception:  # noqa: BLE001 - subscription is already active in DB
            logger.warning("Could not notify paid user %s", activated_for)
    return web.Response(status=200, text="OK")


def run_web_server(bot: Bot) -> web.Application:
    """Build the aiohttp application with health and Platega webhook routes."""
    app = web.Application()
    app["bot"] = bot
    app.router.add_get("/health", health_handler)
    app.router.add_post("/platega/callback", platega_callback_handler)
    return app


async def _serve_web_server(bot: Bot) -> None:
    """Serve the health and webhook endpoints forever (until cancelled)."""
    app = run_web_server(bot)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=PORT)
    await site.start()
    logger.info("Health & webhook server listening on 0.0.0.0:%s", PORT)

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
