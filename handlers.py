"""Telegram handlers.

Contains the /start entry point, the FSM-driven candidate search flow, and the
subscription / referral screens. All user-facing strings are in Russian while
code, comments, logs and identifiers stay in English.
"""

import logging
from html import escape
from typing import Any

from aiogram import Bot, F, Router
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

import db
import llm_service
from config import ADMIN_IDS, MAX_CANDIDATES, SUBSCRIPTION_PRICE_RUB
from parsers import aggregator
from parsers.common import source_badge

logger = logging.getLogger(__name__)

router = Router(name="workscope")


class SearchForm(StatesGroup):
    """FSM states for the candidate search flow."""

    waiting_for_query = State()


# --- Keyboards -----------------------------------------------------------------


def main_menu_keyboard() -> InlineKeyboardMarkup:
    """Main menu shown after /start and on 'Back' navigation."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🎯 Найти кадры", callback_data="search_start")],
            [
                InlineKeyboardButton(
                    text=f"💎 Подписка ({SUBSCRIPTION_PRICE_RUB} ₽/мес)",
                    callback_data="subscription_info",
                )
            ],
            [
                InlineKeyboardButton(
                    text="👥 Пригласить друга (+1 поиск)",
                    callback_data="referral_info",
                )
            ],
        ]
    )


def back_keyboard() -> InlineKeyboardMarkup:
    """Single 'Back' button returning to the main menu."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔙 Назад", callback_data="main_menu")]
        ]
    )


def subscription_keyboard() -> InlineKeyboardMarkup:
    """Subscription screen keyboard with a placeholder payment button."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="💳 Оплатить 200 ₽ (Скоро)",
                    callback_data="payment_placeholder",
                )
            ],
            [InlineKeyboardButton(text="🔙 Назад", callback_data="main_menu")],
        ]
    )


def paywall_keyboard() -> InlineKeyboardMarkup:
    """Paywall keyboard shown when the user is out of free searches."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"💎 Оформить подписку ({SUBSCRIPTION_PRICE_RUB} ₽/мес)",
                    callback_data="subscription_info",
                )
            ],
            [InlineKeyboardButton(text="🔙 Назад", callback_data="main_menu")],
        ]
    )


def cancel_keyboard() -> InlineKeyboardMarkup:
    """Keyboard shown while awaiting the candidate description."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="❌ Отмена", callback_data="main_menu")]
        ]
    )


# --- Screens -------------------------------------------------------------------


def welcome_text(free_searches_left: int) -> str:
    return (
        "🔭 <b>WorkScope</b> — прицельный поиск сильных кадров для вашего бизнеса.\n\n"
        "Мы автоматически сканируем площадки, отсеиваем 95% неподходящих анкет "
        "и приносим только лучших кандидатов за 1 минуту.\n\n"
        f"🎁 Доступно бесплатных поисков: <b>{free_searches_left}</b>"
    )


# --- /start --------------------------------------------------------------------


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    """Register the user, process referrals and show the main menu."""
    await state.clear()

    user_id = message.from_user.id
    username = message.from_user.username

    user, created = await db.get_or_create_user(user_id, username)

    # Payload is everything after "/start ", e.g. "ref_123456".
    payload = ""
    if message.text and len(message.text.split(maxsplit=1)) > 1:
        payload = message.text.split(maxsplit=1)[1].strip()

    if created and payload.startswith("ref_"):
        raw_referrer = payload[len("ref_") :]
        if raw_referrer.isdigit():
            await db.apply_referral(int(raw_referrer), user_id)
            # Re-read so the welcome reflects the up-to-date balance of new user.
            user = await db.get_user(user_id) or user

    await message.answer(
        welcome_text(user["free_searches_left"]),
        reply_markup=main_menu_keyboard(),
    )


@router.callback_query(F.data == "main_menu")
async def cb_main_menu(callback: CallbackQuery, state: FSMContext) -> None:
    """Return to the main menu and reset any pending FSM state."""
    await state.clear()
    user = await db.get_user(callback.from_user.id)
    free_left = user["free_searches_left"] if user else 0
    await callback.message.answer(
        welcome_text(free_left),
        reply_markup=main_menu_keyboard(),
    )
    await callback.answer()


# --- Search flow ---------------------------------------------------------------


@router.callback_query(F.data == "search_start")
async def cb_search_start(callback: CallbackQuery, state: FSMContext) -> None:
    """Gate the search behind access rights, then ask for the description."""
    is_admin = callback.from_user.id in ADMIN_IDS
    user = await db.get_user(callback.from_user.id)
    has_sub = db.has_active_subscription(user)
    free_left = user["free_searches_left"] if user else 0

    if not is_admin and not has_sub and free_left <= 0:
        await callback.message.answer(
            "🚫 Бесплатные поиски закончились.\n\n"
            f"Оформите подписку за {SUBSCRIPTION_PRICE_RUB} ₽/мес, чтобы получить "
            "неограниченные поиски и ежедневный авто-радар новых сильных кандидатов.",
            reply_markup=paywall_keyboard(),
        )
        await callback.answer()
        return

    await state.set_state(SearchForm.waiting_for_query)
    await callback.message.answer(
        "✍️ Опишите идеального кандидата одним сообщением.\n\n"
        "Укажите, пожалуйста:\n"
        "• 🏙 город;\n"
        "• 🎯 роль и ключевые навыки;\n"
        "• 💰 максимальную зарплату;\n"
        "• 🚩 красные флаги (чего избегать).\n\n"
        "Чем подробнее описание, тем точнее подбор.",
        reply_markup=cancel_keyboard(),
    )
    await callback.answer()


@router.message(SearchForm.waiting_for_query, F.text)
async def process_candidate_query(
    message: Message, state: FSMContext, bot: Bot
) -> None:
    """Run the full search pipeline for the user's free-text description."""
    await state.clear()
    user_id = message.from_user.id
    raw_text = (message.text or "").strip()

    if not raw_text:
        await message.answer("Пожалуйста, отправьте описание кандидата текстом.")
        return

    status = await message.answer(
        "🔭 WorkScope сканирует базу и отсеивает неподходящих кандидатов..."
    )

    async def _progress(text: str) -> None:
        """Smoothly edit the status message; never break the flow on failure."""
        try:
            await status.edit_text(text)
        except Exception:  # noqa: BLE001 - a failed edit must not abort the search
            logger.debug("Could not update status message.", exc_info=True)

    try:
        await _progress(
            "🔭 <b>WorkScope</b> анализирует запрос и подбирает ключевые слова..."
        )
        filters = await llm_service.parse_user_query(raw_text)

        await _progress(
            "🔭 <b>WorkScope</b> сканирует площадки: HH.ru, Авито, Работа.ру, "
            "SuperJob и Telegram...\n\n⏳ Обычно это занимает до минуты."
        )
        result = await aggregator.aggregate_resumes(filters)

        if result.raw_count:
            await _progress(
                f"🧠 Нашли <b>{result.raw_count}</b> резюме. ИИ оценивает "
                "кандидатов и отсеивает неподходящих..."
            )
    except Exception as exc:  # noqa: BLE001 - keep the bot responsive on failure
        logger.exception("Search pipeline failed for user %s: %s", user_id, exc)
        await _progress(
            "⚠️ Сервис временно недоступен. Попробуйте ещё раз через минуту."
        )
        return

    # Nothing was retrieved from any source (likely a temporary IP block):
    # inform the user and do NOT charge the search.
    if result.raw_count == 0:
        try:
            await status.delete()
        except Exception:  # noqa: BLE001 - deleting an old message is best-effort
            logger.debug("Could not delete status message.", exc_info=True)
        await message.answer(
            "⚠️ Не удалось получить резюме ни с одной площадки — источники "
            "временно ограничили доступ с нашего сервера.\n\n"
            "Поиск <b>не списан</b>. Попробуйте, пожалуйста, ещё раз через "
            "пару минут.",
            reply_markup=main_menu_keyboard(),
        )
        return

    try:
        await status.delete()
    except Exception:  # noqa: BLE001 - deleting an old message is best-effort
        logger.debug("Could not delete status message.", exc_info=True)

    # Resumes were found, but none matched the requested role. Never show
    # unrelated professions, and do NOT charge the search.
    if not result.candidates:
        logger.info(
            "No matching candidates for user %s (raw=%s, relevant=%s).",
            user_id,
            result.raw_count,
            result.relevant_count,
        )
        await message.answer(
            "🔍 <b>По вашему запросу точных кандидатов не найдено</b> — "
            "попробуйте немного смягчить требования или расширить город.\n\n"
            "Поиск <b>не списан</b>.",
            reply_markup=main_menu_keyboard(),
        )
        return

    # Deliver value first, then charge. Admins (ADMIN_IDS) and active
    # subscribers always search for free.
    user = await db.get_user(user_id)
    is_admin = user_id in ADMIN_IDS
    if not is_admin and not db.has_active_subscription(user):
        await db.deduct_free_search(user_id)
    await db.log_search(user_id, raw_text, filters)

    shown = result.candidates[:MAX_CANDIDATES]
    sources_text = escape(", ".join(result.sources)) if result.sources else "—"
    has_partial = any(candidate.get("partial") for candidate in shown)

    if has_partial:
        header = (
            f"🔎 <b>Нашли {len(shown)} близких кандидатов</b> "
            f"(источники: {sources_text}):\n\n"
            "<i>Точных совпадений не нашлось — показываем ближайшие варианты, "
            "они помечены «⚠️ Частичное совпадение».</i>"
        )
    else:
        header = (
            f"✅ Нашли <b>{len(shown)}</b> сильных кандидатов "
            f"(источники: {sources_text}):"
        )
    await message.answer(header)
    for index, candidate in enumerate(shown, start=1):
        await _send_candidate_card(message, index, candidate)

    await message.answer(
        "Хотите новый подбор? Нажмите «🎯 Найти кадры».",
        reply_markup=main_menu_keyboard(),
    )


@router.message(SearchForm.waiting_for_query)
async def process_non_text(message: Message) -> None:
    """Nudge the user when they send something other than text."""
    await message.answer("Пожалуйста, опишите кандидата текстовым сообщением.")


async def _send_candidate_card(
    message: Message, index: int, candidate: dict[str, Any]
) -> None:
    """Render and send a single candidate card with a resume link."""
    name = escape(str(candidate.get("name") or "Кандидат"))
    age = candidate.get("age")
    age_text = escape(f", {age} лет") if age else ""
    score = escape(str(candidate.get("score", 0)))
    experience = escape(str(candidate.get("experience") or "—"))

    source = candidate.get("source") or source_badge(str(candidate.get("resume_url") or ""))
    badge = escape(f"[{source}]")

    lines = [
        f"👤 <b>{index}. {name}</b>{age_text}",
        f"{badge} · ⭐ <b>Оценка: {score}/10</b>",
    ]
    if candidate.get("partial"):
        lines.append("⚠️ <b>Частичное совпадение</b>")
    lines.extend(
        [
            "",
            f"💼 <b>Опыт:</b> {experience}",
        ]
    )

    pros = candidate.get("pros") or []
    if pros:
        lines.append("")
        lines.append("✅ <b>Плюсы:</b>")
        lines.extend(f"• {escape(str(p))}" for p in pros)

    nuances = candidate.get("nuances") or []
    if nuances:
        lines.append("")
        lines.append("⚠️ <b>Нюансы:</b>")
        lines.extend(f"• {escape(str(n))}" for n in nuances)

    resume_url = candidate.get("resume_url")
    reply_markup = None
    if resume_url:
        reply_markup = InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="🔗 Открыть резюме", url=str(resume_url))]
            ]
        )

    await message.answer("\n".join(lines), reply_markup=reply_markup)


# --- Subscription --------------------------------------------------------------


@router.callback_query(F.data == "subscription_info")
async def cb_subscription_info(callback: CallbackQuery) -> None:
    """Explain subscription benefits and show the placeholder payment button."""
    await callback.message.answer(
        f"💎 <b>Подписка WorkScope — {SUBSCRIPTION_PRICE_RUB} ₽/мес</b>\n\n"
        "Что входит:\n"
        "• ♾ неограниченные поиски кандидатов;\n"
        "• 📡 ежедневный авто-радар: бот сам присылает новых сильных кандидатов;\n"
        "• ⚡️ приоритетная обработка запросов.\n\n"
        "Отмена в любой момент, без скрытых платежей.",
        reply_markup=subscription_keyboard(),
    )
    await callback.answer()


@router.callback_query(F.data == "payment_placeholder")
async def cb_payment_placeholder(callback: CallbackQuery) -> None:
    """Placeholder payment handler (payment integration coming soon)."""
    await callback.answer(
        "Оплата скоро появится — мы уже подключаем платёжную систему.",
        show_alert=True,
    )


# --- Referral ------------------------------------------------------------------


@router.callback_query(F.data == "referral_info")
async def cb_referral_info(callback: CallbackQuery, bot: Bot) -> None:
    """Show the personal referral link and current referral stats."""
    user_id = callback.from_user.id
    user = await db.get_user(user_id)
    referrals_count = user["referrals_count"] if user else 0

    me = await bot.get_me()
    referral_link = f"https://t.me/{me.username}?start=ref_{user_id}"

    await callback.message.answer(
        "👥 <b>Пригласите друга — получите +1 поиск</b>\n\n"
        "За каждого друга, который запустит бота по вашей ссылке, вы получаете "
        "<b>+1 бесплатный поиск</b>.\n\n"
        f"🔗 Ваша ссылка:\n<code>{escape(referral_link)}</code>\n\n"
        f"👤 Приглашено друзей: <b>{referrals_count}</b>",
        reply_markup=back_keyboard(),
    )
    await callback.answer()
