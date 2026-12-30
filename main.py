"""WorkScope bot entry point.

Runs two coroutines concurrently:
  * an aiohttp web server exposing ``GET /health`` (required by Render's
    port-binding health check);
  * the aiogram long-polling loop.

Both are launched through ``asyncio.gather`` so the web service stays up while
the bot handles updates.
"""

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand
from aiohttp import web

import db
from config import BOT_TOKEN, PORT
from handlers import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("workscope.main")


async def health_handler(request: web.Request) -> web.Response:
    """Liveness probe endpoint used by the platform."""
    return web.Response(text="OK", status=200)


async def run_web_server() -> None:
    """Serve the health endpoint and keep the server running forever."""
    app = web.Application()
    app.router.add_get("/health", health_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=PORT)
    await site.start()
    logger.info("Health server listening on 0.0.0.0:%s", PORT)

    try:
        # Block forever; gather() cancels this when polling stops.
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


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
            run_web_server(),
        )
    finally:
        await db.close_db()
        await bot.session.close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        logger.info("Bot stopped by user.")
