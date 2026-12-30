"""Telegram handlers.

Contains the /start entry point, the FSM-driven candidate search flow, and the
subscription / referral screens. All user-facing strings are in Russian while
code, comments, logs and identifiers stay in English.
"""

import logging
import re
from html import escape
from typing import Any, Optional

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)

import db
import diagnostics
from config import (
    ADMIN_CHAT_ID,
    ADMIN_IDS,
    DAILY_SEARCH_LIMIT,
    MAX_CANDIDATES,
    SUBSCRIPTION_PRICE_RUB,
)
from parsers import aggregator
from parsers.common import source_badge

logger = logging.getLogger(__name__)

router = Router(name="workscope")


class SearchStates(StatesGroup):
    """FSM states for the 4-step guided candidate search form."""

    waiting_city = State()
    waiting_role = State()
    waiting_experience = State()
    waiting_salary = State()


class SupportStates(StatesGroup):
    """Lightweight FSM state for the two-way support flow."""

    waiting_support_message = State()


MAIN_MENU_BUTTON = "🏠 Главное меню"


CITY_QUESTION = (
    "📍 Шаг 1/4. В каком городе ищем сотрудника? "
    "(например: Красноярск, Иркутск, Москва)"
)
ROLE_QUESTION = (
    "💼 Шаг 2/4. Кого ищем? Напишите должность "
    "(например: Автослесарь, Бариста, Бухгалтер)"
)
EXPERIENCE_QUESTION = "📊 Шаг 3/4. Опыт работы кандидату обязателен?"
SALARY_QUESTION = (
    "💰 Шаг 4/4. Укажите максимальный бюджет по зарплате в месяц "
    "(точная цифра в рублях, например: 70000, или нажмите Пропустить):"
)


# --- Keyboards -----------------------------------------------------------------


def main_menu_keyboard() -> InlineKeyboardMarkup:
    """Main menu shown after /start and on 'Back' navigation."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔎 Найти кадры", callback_data="search_start")],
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
            [InlineKeyboardButton(text="🆘 Поддержка", callback_data="support_start")],
        ]
    )


def persistent_menu_keyboard() -> ReplyKeyboardMarkup:
    """Single persistent bottom button that opens /start from anywhere."""
    return ReplyKeyboardMarkup(
        keyboard=[[KeyboardButton(text=MAIN_MENU_BUTTON)]],
        resize_keyboard=True,
        is_persistent=True,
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
                    text=f"💳 Оплатить {SUBSCRIPTION_PRICE_RUB} ₽/мес (Скоро)",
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
    """Single 'Cancel' button shown on the city and role steps."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="❌ Отмена", callback_data="main_menu")]
        ]
    )


def salary_keyboard() -> InlineKeyboardMarkup:
    """Step 4 keyboard: skip the optional salary budget or cancel."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="⏭ Пропустить", callback_data="skip_salary")],
            [InlineKeyboardButton(text="❌ Отмена", callback_data="main_menu")],
        ]
    )


def experience_keyboard() -> InlineKeyboardMarkup:
    """Step 3 keyboard: is work experience mandatory for the candidate?"""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Да, нужен опыт", callback_data="exp_required:yes"
                )
            ],
            [
                InlineKeyboardButton(
                    text="🟢 Нет, можно без опыта", callback_data="exp_required:no"
                )
            ],
        ]
    )


# --- Screens -------------------------------------------------------------------


def welcome_text(free_searches_left: int, unlimited: bool = False) -> str:
    if unlimited:
        status = "♾ <b>Безлимит</b> (администратор)"
    else:
        status = f"🎁 Доступно бесплатных поисков: <b>{free_searches_left}</b>"
    return (
        "🔭 <b>WorkScope</b> — живые кадры для малого бизнеса: "
        "кафе, пункты выдачи, автосервисы и магазины.\n\n"
        "За <b>20 секунд</b> находим <b>4 актуальных локальных кандидатов</b> "
        "на HH.ru, SuperJob и Авито — без бесконечного просмотра анкет.\n\n"
        "ИИ отсеивает неподходящих и показывает, кого звать на собеседование первым.\n"
        "🎁 <b>1 бесплатный демо-поиск в подарок при старте.</b>\n\n"
        f"{status}"
    )


async def _show_start(message: Message, user_id: int) -> None:
    """Render the /start welcome screen with inline buttons and persistent menu.

    Telegram allows only one keyboard type per message, so the inline buttons and
    the persistent bottom button are sent as two companion messages.
    """
    user = await db.get_user(user_id)
    free_left = user["free_searches_left"] if user else 0
    await message.answer(
        welcome_text(free_left, unlimited=user_id in ADMIN_IDS),
        reply_markup=main_menu_keyboard(),
    )
    await message.answer(
        "👇 Кнопка «🏠 Главное меню» всегда доступна внизу — "
        "нажмите её, чтобы вернуться сюда из любого шага.",
        reply_markup=persistent_menu_keyboard(),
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

    await _show_start(message, user_id)


@router.message(F.text == MAIN_MENU_BUTTON)
async def persistent_main_menu(message: Message, state: FSMContext) -> None:
    """Cancel any active FSM state and reopen the /start screen."""
    await state.clear()
    await _show_start(message, message.from_user.id)


@router.callback_query(F.data == "main_menu")
async def cb_main_menu(callback: CallbackQuery, state: FSMContext) -> None:
    """Return to the main menu and reset any pending FSM state."""
    await state.clear()
    await _show_start(callback.message, callback.from_user.id)
    await callback.answer()


# --- Support (two-way via ADMIN_CHAT_ID reply) ----------------------------------


@router.callback_query(F.data == "support_start")
async def cb_support_start(callback: CallbackQuery, state: FSMContext) -> None:
    """Ask the user for a single support message."""
    await state.set_state(SupportStates.waiting_support_message)
    await callback.message.answer(
        "🆘 <b>Поддержка WorkScope</b>\n\n"
        "Напишите ваш вопрос или предложение одним сообщением — "
        "мы ответим вам прямо здесь в боте.",
        reply_markup=cancel_keyboard(),
    )
    await callback.answer()


@router.message(SupportStates.waiting_support_message, F.text)
async def support_message_text(
    message: Message, state: FSMContext, bot: Bot
) -> None:
    """Forward a user's support message to the admin and return to /start."""
    text = (message.text or "").strip()
    if text == MAIN_MENU_BUTTON:  # handled by persistent_main_menu above
        return
    if not text:
        return

    user = message.from_user
    user_id = user.id
    full_name = escape(user.full_name, quote=False)
    username = escape(f"@{user.username}", quote=False) if user.username else "—"
    admin_text = (
        f"[SUPPORT_USER_ID:{user_id}]\n"
        "🆘 <b>Новое обращение в поддержку</b>\n"
        f"👤 Имя: {full_name}\n"
        f"🔗 Username: {username}\n"
        f"💬 Сообщение:\n{escape(text, quote=False)}"
    )
    await bot.send_message(ADMIN_CHAT_ID, admin_text)

    await state.clear()
    await message.answer(
        "✅ Сообщение отправлено в поддержку! Ответ придёт прямо в этот чат."
    )
    await _show_start(message, user_id)


@router.message(SupportStates.waiting_support_message, ~F.text)
async def support_message_non_text(message: Message) -> None:
    """Nudge the user when a non-text message arrives in the support state."""
    await message.answer(
        "Пожалуйста, напишите вопрос текстом одним сообщением — "
        "мы ответим вам прямо здесь в боте.",
        reply_markup=cancel_keyboard(),
    )


@router.message(F.reply_to_message, F.text)
async def admin_support_reply(message: Message, bot: Bot) -> None:
    """Reply to a [SUPPORT_USER_ID:...] bot message to answer that user."""
    if str(message.chat.id) != str(ADMIN_CHAT_ID):
        return
    replied = message.reply_to_message
    source_text = (replied.text or replied.caption or "") if replied else ""
    match = re.search(r"\[SUPPORT_USER_ID:(\d+)\]", source_text)
    if not match:
        return
    reply_text = (message.text or "").strip()
    if not reply_text:
        return

    await bot.send_message(
        int(match.group(1)),
        f"💬 Ответ поддержки:\n\n{escape(reply_text, quote=False)}",
    )
    await message.answer("✅ Ответ отправлен пользователю.")


# --- Search flow ---------------------------------------------------------------


def _parse_salary(text: str) -> Optional[int]:
    """Parse a free-text salary budget into an integer (None = no limit)."""
    lowered = (text or "").lower()
    if any(
        token in lowered
        for token in ("не важн", "неважн", "любой", "any", "без огранич")
    ):
        return None
    digits = re.sub(r"[^\d]", "", lowered)
    return int(digits) if digits else None


def _build_filters(
    city: Optional[str],
    role: Optional[str],
    salary_max: Optional[int],
    experience_required: bool,
) -> dict[str, Any]:
    """Assemble canonical search filters from the 4-step form answers."""
    city = (city or "").strip()
    role = (role or "").strip()

    keywords = [role] if role else []
    raw_text = ", ".join(part for part in (city, role) if part)

    return {
        "city": city or None,
        "keywords": keywords,
        "keywords_list": keywords,
        "salary_max": salary_max,
        "experience_required": bool(experience_required),
        "must_have": [],
        "red_flags": [],
        "raw_text": raw_text,
    }


async def _show_step(
    callback: CallbackQuery, text: str, keyboard: InlineKeyboardMarkup
) -> None:
    """Turn the current step message into the next one (fallback: send new)."""
    try:
        await callback.message.edit_text(text, reply_markup=keyboard)
    except Exception:  # noqa: BLE001 - editing an old message may fail
        logger.debug("Could not edit step message; sending a new one.", exc_info=True)
        await callback.message.answer(text, reply_markup=keyboard)


@router.callback_query(F.data == "search_start")
async def cb_search_start(callback: CallbackQuery, state: FSMContext) -> None:
    """Gate the search behind access rights, then start the 4-step form."""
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

    # Active Pro subscribers get a generous daily allowance, reset at 00:00 UTC.
    if (
        not is_admin
        and has_sub
        and await db.get_daily_used(callback.from_user.id) >= DAILY_SEARCH_LIMIT
    ):
        await callback.message.answer(
            f"🚫 Достигнут дневной лимит — <b>{DAILY_SEARCH_LIMIT} поисков в день</b>.\n\n"
            "Лимит автоматически обновится в 00:00 UTC. Спасибо, что пользуетесь "
            "WorkScope!",
            reply_markup=main_menu_keyboard(),
        )
        await callback.answer()
        return

    await state.set_state(SearchStates.waiting_city)
    await state.update_data(
        city=None, role=None, experience_required=None, salary_max=None
    )
    await callback.message.answer(CITY_QUESTION, reply_markup=cancel_keyboard())
    await callback.answer()


# --- Step 1: city --------------------------------------------------------------


@router.message(SearchStates.waiting_city, F.text)
async def step_city_text(message: Message, state: FSMContext) -> None:
    """Step 1 answered with a city; move on to the role."""
    city = (message.text or "").strip()
    if not city:
        await message.answer(
            "Пожалуйста, напишите город текстом.",
            reply_markup=cancel_keyboard(),
        )
        return
    await state.update_data(city=city)
    await state.set_state(SearchStates.waiting_role)
    await message.answer(ROLE_QUESTION, reply_markup=cancel_keyboard())


@router.message(SearchStates.waiting_city, ~F.text)
async def step_city_non_text(message: Message) -> None:
    """Nudge the user when step 1 receives something other than text."""
    await message.answer(
        "Пожалуйста, напишите город текстом.",
        reply_markup=cancel_keyboard(),
    )


# --- Step 2: role --------------------------------------------------------------


@router.message(SearchStates.waiting_role, F.text)
async def step_role_text(message: Message, state: FSMContext) -> None:
    """Step 2 answered with a role; move on to the experience question."""
    role = (message.text or "").strip()
    if not role:
        await message.answer(
            "Пожалуйста, напишите должность текстом.",
            reply_markup=cancel_keyboard(),
        )
        return
    await state.update_data(role=role)
    await state.set_state(SearchStates.waiting_experience)
    await message.answer(EXPERIENCE_QUESTION, reply_markup=experience_keyboard())


@router.message(SearchStates.waiting_role, ~F.text)
async def step_role_non_text(message: Message) -> None:
    """Nudge the user when step 2 receives something other than text."""
    await message.answer(
        "Пожалуйста, напишите должность текстом.",
        reply_markup=cancel_keyboard(),
    )


# --- Step 3: experience --------------------------------------------------------


@router.callback_query(F.data.startswith("exp_required:"))
async def cb_experience(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 3 answered with a button; move on to the salary budget."""
    experience_required = callback.data.split(":", 1)[1] == "yes"
    await state.update_data(experience_required=experience_required)
    await state.set_state(SearchStates.waiting_salary)
    await _show_step(callback, SALARY_QUESTION, salary_keyboard())
    await callback.answer()


@router.message(SearchStates.waiting_experience)
async def step_experience_text(message: Message) -> None:
    """Nudge the user to answer step 3 with one of the buttons."""
    await message.answer(
        "Пожалуйста, выберите вариант кнопкой ниже:",
        reply_markup=experience_keyboard(),
    )


# --- Step 4: salary ------------------------------------------------------------


@router.callback_query(F.data == "skip_salary")
async def cb_skip_salary(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 4 skipped (no budget limit): run the search."""
    data = await state.get_data()
    await state.clear()
    filters = _build_filters(
        data.get("city"),
        data.get("role"),
        None,
        data.get("experience_required", False),
    )
    await callback.answer()
    await _run_search(callback.message, callback.from_user.id, filters)


@router.message(SearchStates.waiting_salary, F.text)
async def step_salary_text(message: Message, state: FSMContext) -> None:
    """Step 4 answered with a budget; run the search."""
    salary_max = _parse_salary(message.text or "")
    data = await state.get_data()
    await state.clear()
    filters = _build_filters(
        data.get("city"),
        data.get("role"),
        salary_max,
        data.get("experience_required", False),
    )
    await _run_search(message, message.from_user.id, filters)


@router.message(SearchStates.waiting_salary, ~F.text)
async def step_salary_non_text(message: Message) -> None:
    """Nudge the user when step 4 receives something other than text."""
    await message.answer(
        "Пожалуйста, введите сумму числом или нажмите «⏭ Пропустить».",
        reply_markup=salary_keyboard(),
    )


# --- Search pipeline -----------------------------------------------------------


async def _run_search(
    message: Message, user_id: int, filters: dict[str, Any]
) -> None:
    """Run the full search pipeline for filters collected from the 4-step form."""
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
        await _report_pipeline_exception(message.bot, filters, exc)
        return

    trace = result.trace

    # Nothing was retrieved from any source (likely a temporary IP block):
    # inform the user and do NOT charge the search.
    if result.raw_count == 0:
        if trace:
            trace.delivery = "нет резюме ни с одной площадки — поиск не списан"
        await _safe_delete(status)
        await message.answer(
            "⚠️ Не удалось получить резюме ни с одной площадки — источники "
            "временно ограничили доступ с нашего сервера.\n\n"
            "Поиск <b>не списан</b>. Попробуйте, пожалуйста, ещё раз через "
            "пару минут.",
            reply_markup=main_menu_keyboard(),
        )
        await _send_diagnostic_report(message.bot, trace)
        return

    await _safe_delete(status)

    # Resumes were found, but none matched the requested role. Never show
    # unrelated professions, and do NOT charge the search.
    if not result.candidates:
        logger.info(
            "No matching candidates for user %s (raw=%s, relevant=%s).",
            user_id,
            result.raw_count,
            result.relevant_count,
        )
        if trace:
            trace.delivery = "0 кандидатов (точных совпадений нет) — поиск не списан"
        await message.answer(
            "🔍 <b>По вашему запросу точных кандидатов не найдено</b> — "
            "попробуйте немного смягчить требования или расширить город.\n\n"
            "Поиск <b>не списан</b>.",
            reply_markup=main_menu_keyboard(),
        )
        await _send_diagnostic_report(message.bot, trace)
        return

    # Deliver value first, then charge. Admins (ADMIN_IDS) always search for
    # free; active subscribers consume their generous daily allowance.
    user = await db.get_user(user_id)
    is_admin = user_id in ADMIN_IDS
    if not is_admin:
        if db.has_active_subscription(user):
            await db.consume_daily_search(user_id)
        else:
            await db.deduct_free_search(user_id)
    await db.log_search(user_id, filters.get("raw_text", ""), filters)

    shown = result.candidates[:MAX_CANDIDATES]
    sources_text = escape(", ".join(result.sources)) if result.sources else "—"

    header = (
        f"🏆 Топ-{MAX_CANDIDATES} лучших кандидата по вашему запросу "
        f"(источники: {sources_text}):"
    )
    await message.answer(header)
    for index, candidate in enumerate(shown, start=1):
        await _send_candidate_card(message, index, candidate)

    await message.answer(
        "Хотите новый подбор? Нажмите «🎯 Найти кадры».",
        reply_markup=main_menu_keyboard(),
    )

    if trace:
        trace.delivery = (
            f"доставлено {len(shown)} карточек: Telegram OK, БД записана, "
            "поиск списан"
        )
    # The black-box report is strictly manual: it auto-sends only on a hard
    # failure with 0 candidates. The admin replays the last trace via /diag.
    await _send_diagnostic_report(message.bot, trace)


async def _safe_delete(message: Message) -> None:
    """Delete a message, ignoring failures (best-effort cleanup)."""
    try:
        await message.delete()
    except Exception:  # noqa: BLE001 - deleting an old message is best-effort
        logger.debug("Could not delete status message.", exc_info=True)


async def _send_diagnostic_report(
    bot: Bot, trace: Optional[diagnostics.DiagnosticTrace]
) -> None:
    """Send ONE black-box report to every admin, only for a hard failure.

    Auto-sends only when the search delivered 0 candidates AND a hard error was
    recorded, so routine warnings never spam the owner. The full trace stays
    available on demand via the /diag admin command.
    """
    if trace is None or not trace.should_auto_report:
        return
    text = trace.render()
    for admin_id in ADMIN_IDS:
        try:
            await bot.send_message(admin_id, text)
        except Exception as exc:  # noqa: BLE001 - one bad admin must not break others
            logger.warning("Failed to send diagnostic to admin %s: %s", admin_id, exc)


async def _report_pipeline_exception(
    bot: Bot, filters: dict[str, Any], exc: BaseException
) -> None:
    """Record an unhandled pipeline exception and send the black-box report."""
    trace = diagnostics.get_last_trace() or diagnostics.DiagnosticTrace(
        filters=dict(filters)
    )
    trace.error("pipeline", f"необработанное исключение: {exc}")
    trace.delivery = "прервано до доставки"
    diagnostics.set_last_trace(trace)
    await _send_diagnostic_report(bot, trace)


@router.message(Command("diag"))
async def cmd_diag(message: Message) -> None:
    """Admin-only: replay the last search's full black-box trace on demand."""
    if message.from_user is None or message.from_user.id not in ADMIN_IDS:
        await message.answer("Команда доступна только администратору.")
        return
    trace = diagnostics.get_last_trace()
    if trace is None:
        await message.answer("Пока не было ни одного поиска — диагностика пуста.")
        return
    await message.answer(trace.render())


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
        "",
        f"💼 <b>Опыт:</b> {experience}",
    ]

    pros = candidate.get("pros") or []
    if pros:
        lines.append("")
        lines.append("✅ <b>Факты и плюсы:</b>")
        lines.extend(f"• {escape(str(p))}" for p in pros)

    risks = candidate.get("risks") or []
    if risks:
        lines.append("")
        lines.append("⚠️ <b>На что обратить внимание:</b>")
        lines.extend(f"• {escape(str(r))}" for r in risks)

    question = candidate.get("question")
    if question:
        lines.append("")
        lines.append(
            f"🎯 <b>Что спросить на собеседовании:</b> {escape(str(question))}"
        )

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
