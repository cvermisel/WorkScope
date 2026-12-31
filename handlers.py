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
    AUTO_RADAR_MAX_CANDIDATES,
    AUTO_RADAR_MIN_SCORE,
    MAX_CANDIDATES,
    PUBLIC_OFFER_URL,
    RENEWAL_REMINDER_HOURS,
    SUBSCRIPTION_DAILY_LIMIT,
    SUBSCRIPTION_DAYS,
    SUBSCRIPTION_PRICE_RUB,
)
from parsers import aggregator
from parsers.common import source_badge
from payments import platega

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
    "(например: Автослесарь, Бариста, Бухгалтер, "
    "Оператор ПВЗ Wildberries / Ozon)"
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
    """Subscription screen keyboard with the active SBP payment button."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"💳 Оплатить {SUBSCRIPTION_PRICE_RUB} ₽ по СБП",
                    callback_data="payment_sbp",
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
                    text=(
                        f"💎 Оформить подписку "
                        f"({SUBSCRIPTION_PRICE_RUB} ₽ / {SUBSCRIPTION_DAYS} дней)"
                    ),
                    callback_data="subscription_info",
                )
            ],
            [InlineKeyboardButton(text="🔙 Назад", callback_data="main_menu")],
        ]
    )


def payment_keyboard(redirect_url: str, order_id: str) -> InlineKeyboardMarkup:
    """Payment link + idempotent status-check button."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"🔗 Перейти к оплате ({SUBSCRIPTION_PRICE_RUB} ₽)",
                    url=redirect_url,
                )
            ],
            [
                InlineKeyboardButton(
                    text="🔄 Проверить оплату",
                    callback_data=f"check_payment:{order_id}",
                )
            ],
            [InlineKeyboardButton(text="🔙 Назад", callback_data="main_menu")],
        ]
    )


def check_payment_keyboard(order_id: str) -> InlineKeyboardMarkup:
    """Keyboard shown while a payment is still pending."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🔄 Проверить оплату",
                    callback_data=f"check_payment:{order_id}",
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


def welcome_text(
    free_searches_left: int,
    unlimited: bool = False,
    sub_until: Optional[Any] = None,
) -> str:
    if unlimited:
        status = "♾ <b>Безлимит</b> (администратор)"
    elif db.has_active_subscription({"sub_until": sub_until}):
        date_text = (
            sub_until.strftime("%d.%m.%Y")
            if hasattr(sub_until, "strftime")
            else str(sub_until)[:10]
        )
        status = (
            f"💎 <b>Подписка активна</b> до {date_text} · "
            f"до {SUBSCRIPTION_DAILY_LIMIT} поисков/день"
        )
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
    """Render the /start welcome screen; attach the persistent button ONCE.

    On the very first /start (`offer_shown = FALSE`) a companion message carries
    the public offer notice plus the persistent bottom keyboard. The offer flag
    is flipped atomically in PostgreSQL, so every subsequent /start or
    '🏠 Главное меню' press sends ONLY the welcome message — no second message
    and no stickers ever again.
    """
    user = await db.get_user(user_id)
    free_left = db.free_quota_remaining(user)
    sub_until = user["sub_until"] if user else None
    await message.answer(
        welcome_text(
            free_left,
            unlimited=user_id in ADMIN_IDS,
            sub_until=sub_until,
        ),
        reply_markup=main_menu_keyboard(),
    )
    if user is not None and not user["offer_shown"]:
        if await db.mark_offer_shown(user_id):
            await message.answer(
                "📄 Продолжая пользоваться ботом, вы принимаете условия "
                f"<a href='{PUBLIC_OFFER_URL}'>"
                "Пользовательского соглашения (оферты)</a>.",
                parse_mode="HTML",
                disable_web_page_preview=True,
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
    free_left = db.free_quota_remaining(user)

    if not is_admin and not has_sub and free_left <= 0:
        await callback.message.answer(
            "🚫 Бесплатные поиски закончились.\n\n"
            f"Оформите подписку за {SUBSCRIPTION_PRICE_RUB} ₽ / {SUBSCRIPTION_DAYS} дней, "
            f"чтобы получить до {SUBSCRIPTION_DAILY_LIMIT} поисков в день и "
            "ежедневный авто-радар новых сильных кандидатов.",
            reply_markup=paywall_keyboard(),
        )
        await callback.answer()
        return

    # Active subscribers get up to SUBSCRIPTION_DAILY_LIMIT searches/day (00:00 UTC).
    if (
        not is_admin
        and has_sub
        and await db.get_daily_used(callback.from_user.id) >= SUBSCRIPTION_DAILY_LIMIT
    ):
        await callback.message.answer(
            f"🚫 Достигнут дневной лимит — <b>{SUBSCRIPTION_DAILY_LIMIT} поисков в день</b>.\n\n"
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
    await _run_search(callback.message, callback.from_user.id, filters, state)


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
    await _run_search(message, message.from_user.id, filters, state)


@router.message(SearchStates.waiting_salary, ~F.text)
async def step_salary_non_text(message: Message) -> None:
    """Nudge the user when step 4 receives something other than text."""
    await message.answer(
        "Пожалуйста, введите сумму числом или нажмите «⏭ Пропустить».",
        reply_markup=salary_keyboard(),
    )


# --- Search pipeline -----------------------------------------------------------


async def _run_search(
    message: Message,
    user_id: int,
    filters: dict[str, Any],
    state: FSMContext,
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
    # free; active subscribers use their 30/day allowance; everyone else uses
    # the single free demo search followed by any referral bonus searches.
    user = await db.get_user(user_id)
    has_sub = db.has_active_subscription(user)
    is_admin = user_id in ADMIN_IDS
    if not is_admin:
        if has_sub:
            await db.consume_daily_search(user_id)
        else:
            await db.consume_non_subscriber_search(user_id)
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

    # Keep the last filters so an active subscriber can activate a daily radar
    # by clicking the inline button below (no sensitive data in callback_data).
    await state.update_data(last_filters=filters)
    results_keyboard = main_menu_keyboard()
    if has_sub:
        results_keyboard.inline_keyboard.insert(
            0,
            [
                InlineKeyboardButton(
                    text="📡 Авто-радар по этому запросу",
                    callback_data="radar_enable",
                )
            ],
        )
    await message.answer(
        "Хотите новый подбор? Нажмите «🔎 Найти кадры».",
        reply_markup=results_keyboard,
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


def _candidate_card_content(
    index: int, candidate: dict[str, Any]
) -> tuple[str, Optional[InlineKeyboardMarkup]]:
    """Build the text and inline resume button for one candidate card."""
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
    return "\n".join(lines), reply_markup


async def _send_candidate_card(
    message: Message, index: int, candidate: dict[str, Any]
) -> None:
    """Render and send a single candidate card with a resume link."""
    text, reply_markup = _candidate_card_content(index, candidate)
    await message.answer(text, reply_markup=reply_markup)


# --- Subscription & Platega SBP payments ----------------------------------------


@router.callback_query(F.data == "subscription_info")
async def cb_subscription_info(callback: CallbackQuery) -> None:
    """Explain subscription benefits and show the active SBP payment button."""
    await callback.message.answer(
        f"💎 <b>Подписка WorkScope — {SUBSCRIPTION_PRICE_RUB} ₽ / {SUBSCRIPTION_DAYS} дней</b>\n\n"
        "Что входит:\n"
        f"• до <b>{SUBSCRIPTION_DAILY_LIMIT} поисков в день</b>;\n"
        "• 📡 ежедневный авто-радар в <b>10:00 МСК</b>: бот сам присылает до 2 "
        "новых кандидатов с оценкой от 7/10;\n"
        "• ⚡️ приоритетная обработка запросов.\n\n"
        "Без скрытых автосписаний: продление только вручную раз в 30 дней.\n"
        f"<a href='{PUBLIC_OFFER_URL}'>Пользовательское соглашение (оферта)</a>",
        reply_markup=subscription_keyboard(),
        disable_web_page_preview=True,
    )
    await callback.answer()


@router.callback_query(F.data == "payment_sbp")
async def cb_payment_sbp(callback: CallbackQuery) -> None:
    """Create a pending order and request an SBP payment URL from Platega."""
    user_id = callback.from_user.id
    if not platega.is_configured():
        await callback.message.answer(
            "💳 Оплата по СБП пока недоступна: платёжные ключи ещё не подключены.\n\n"
            "Напишите в «🆘 Поддержку» — поможем активировать подписку.",
            reply_markup=back_keyboard(),
        )
        await callback.answer()
        return

    order_id = await db.create_order(user_id, SUBSCRIPTION_PRICE_RUB)
    try:
        payment = await platega.create_sbp_payment(
            order_id=order_id,
            user_id=user_id,
            amount=SUBSCRIPTION_PRICE_RUB,
            username=callback.from_user.username,
        )
    except platega.PlategaError as exc:
        logger.warning("Platega payment creation failed for %s: %s", user_id, exc)
        await callback.message.answer(
            "⚠️ Не удалось сформировать ссылку на оплату. Попробуйте чуть позже "
            "или напишите в «🆘 Поддержку».",
            reply_markup=back_keyboard(),
        )
        await callback.answer()
        return

    await db.attach_platega_tx(order_id, payment["transaction_id"])
    await callback.message.answer(
        f"💳 <b>Подписка WorkScope — {SUBSCRIPTION_PRICE_RUB} ₽ / {SUBSCRIPTION_DAYS} дней</b>\n\n"
        "Оплатите по СБП по ссылке ниже, затем нажмите «🔄 Проверить оплату».\n"
        "Автоматических списаний нет — продление только вручную.",
        reply_markup=payment_keyboard(payment["redirect"], order_id),
        disable_web_page_preview=True,
    )
    await callback.answer()


@router.callback_query(F.data.startswith("check_payment:"))
async def cb_check_payment(callback: CallbackQuery) -> None:
    """Check a pending order via Platega; idempotently activate on CONFIRMED."""
    order_id = (callback.data or "").split(":", 1)[1]
    order = await db.get_order(order_id)
    if order is None or int(order["user_id"]) != callback.from_user.id:
        await callback.answer("Заказ не найден.", show_alert=True)
        return
    if order["status"] == "paid":
        await callback.message.answer(
            "✅ Подписка уже активна — повторно оплачивать не нужно.",
            reply_markup=main_menu_keyboard(),
        )
        await callback.answer()
        return

    status = ""
    if order["platega_tx_id"]:
        status = await platega.get_transaction_status(order["platega_tx_id"])
    if status == "CONFIRMED":
        activated_for = await db.mark_order_paid(order_id, order["platega_tx_id"])
        if activated_for is not None:
            await notify_subscription_paid(callback.bot, activated_for)
        else:
            await callback.message.answer(
                "✅ Подписка уже активна — повторно оплачивать не нужно.",
                reply_markup=main_menu_keyboard(),
            )
    else:
        await callback.message.answer(
            "⏳ Оплата ещё не поступила. После оплаты в СБП нажмите "
            "«🔄 Проверить оплату» ещё раз.",
            reply_markup=check_payment_keyboard(order_id),
        )
    await callback.answer()


async def process_platega_confirmation(
    tx_id: str, order_id: str = "", amount: Optional[Any] = None
) -> Optional[int]:
    """Map a CONFIRMED webhook to an order and activate it exactly once.

    Returns the user_id only when this webhook performed the pending -> paid
    transition; duplicate webhooks return None.
    """
    if amount is not None:
        try:
            if float(amount) < SUBSCRIPTION_PRICE_RUB:
                logger.warning("Ignoring underpaid Platega webhook tx=%s", tx_id)
                return None
        except (TypeError, ValueError):
            return None
    if order_id:
        return await db.mark_order_paid(order_id, tx_id or None)
    if tx_id:
        order = await db.get_order_by_tx(tx_id)
        if order is not None:
            return await db.mark_order_paid(str(order["order_id"]), tx_id)
    return None


async def notify_subscription_paid(bot: Bot, user_id: int) -> None:
    """Tell the user their subscription is active."""
    await bot.send_message(
        user_id,
        f"✅ <b>Оплата получена! Подписка WorkScope активна на {SUBSCRIPTION_DAYS} дней.</b>\n\n"
        f"До {SUBSCRIPTION_DAILY_LIMIT} поисков в день, ежедневный авто-радар в 10:00 МСК "
        "и приоритетная обработка.\n"
        "Автоматических списаний нет — продление вручную.",
        reply_markup=main_menu_keyboard(),
    )


# --- Auto-Radar (10:00 MSK / 07:00 UTC) -----------------------------------------


@router.callback_query(F.data == "radar_enable")
async def cb_radar_enable(callback: CallbackQuery, state: FSMContext) -> None:
    """Save or replace the active subscriber's daily radar for the last search."""
    user = await db.get_user(callback.from_user.id)
    if not db.has_active_subscription(user) and callback.from_user.id not in ADMIN_IDS:
        await callback.answer(
            "Авто-радар доступен активным подписчикам.", show_alert=True
        )
        return
    filters = (await state.get_data()).get("last_filters") or {}
    city = str(filters.get("city") or "").strip()
    role = " ".join(
        filters.get("keywords") or filters.get("keywords_list") or []
    ).strip()
    if not city and not role:
        await callback.answer(
            "Сначала выполните поиск, чтобы настроить авто-радар.", show_alert=True
        )
        return
    await db.save_auto_radar(
        callback.from_user.id,
        city,
        role,
        filters.get("salary_max"),
        bool(filters.get("experience_required")),
    )
    await callback.message.answer(
        "📡 <b>Авто-радар включён!</b>\n\n"
        f"Запрос: {escape(role or 'любая должность')} · {escape(city or 'любой город')}\n"
        f"Каждый день в 10:00 МСК пришлём до {AUTO_RADAR_MAX_CANDIDATES} новых "
        f"кандидатов с оценкой от {AUTO_RADAR_MIN_SCORE}/10 (только неповторимых).\n\n"
        "Чтобы сменить запрос, выполните новый поиск и снова нажмите кнопку радара.",
        reply_markup=back_keyboard(),
    )
    await callback.answer()


async def run_auto_radar(bot: Bot) -> None:
    """Execute active radars, sending only new strong candidates (<=2 per user)."""
    radars = await db.get_active_radars()
    for radar in radars:
        user_id = int(radar["user_id"])
        filters = _build_filters(
            radar.get("city"),
            radar.get("role"),
            radar.get("budget"),
            bool(radar.get("experience")),
        )
        try:
            result = await aggregator.aggregate_resumes(filters)
        except Exception as exc:  # noqa: BLE001 - one radar must not stop the rest
            logger.exception("Auto-radar pipeline failed for user %s: %s", user_id, exc)
            continue

        strong = sorted(
            (
                c
                for c in result.candidates
                if (c.get("score") or 0) >= AUTO_RADAR_MIN_SCORE
            ),
            key=lambda c: c.get("score") or 0,
            reverse=True,
        )
        sent = 0
        for candidate in strong:
            if sent >= AUTO_RADAR_MAX_CANDIDATES:
                break
            url = str(candidate.get("resume_url") or "").strip()
            if not url:
                continue
            # Atomically claim the URL FIRST (ON CONFLICT DO NOTHING) so already
            # delivered candidates are skipped and concurrent runs never repeat.
            if not await db.mark_resume_sent(user_id, url):
                continue
            try:
                text, markup = _candidate_card_content(sent + 1, candidate)
                await bot.send_message(user_id, text, reply_markup=markup)
            except Exception as exc:  # noqa: BLE001 - keep other deliveries alive
                logger.warning("Auto-radar delivery failed for %s: %s", user_id, exc)
                continue
            sent += 1
            if sent >= AUTO_RADAR_MAX_CANDIDATES:
                break
        if sent:
            logger.info("Auto-radar delivered %s candidates to %s", sent, user_id)


async def send_renewal_reminders(bot: Bot) -> None:
    """Remind subscribers whose subscription expires within 48 hours (once)."""
    for user_id in await db.get_subscribers_expiring_soon(RENEWAL_REMINDER_HOURS):
        if not await db.claim_renewal_reminder(user_id, RENEWAL_REMINDER_HOURS):
            continue
        try:
            await bot.send_message(
                user_id,
                "⏰ <b>Подписка WorkScope истекает менее чем через 48 часов.</b>\n\n"
                f"Продлите её на {SUBSCRIPTION_DAYS} дней за {SUBSCRIPTION_PRICE_RUB} ₽, "
                f"чтобы сохранить до {SUBSCRIPTION_DAILY_LIMIT} поисков в день и "
                "ежедневный авто-радар в 10:00 МСК.\n"
                "Автоматических списаний нет — продление вручную.",
                reply_markup=subscription_keyboard(),
            )
        except Exception as exc:  # noqa: BLE001 - one failed DM must not stop others
            logger.warning("Renewal reminder failed for %s: %s", user_id, exc)


async def daily_radar_job(bot: Bot) -> None:
    """Run all daily radar tasks: auto-radars + renewal reminders."""
    try:
        await run_auto_radar(bot)
    except Exception as exc:  # noqa: BLE001 - scheduler must survive any failure
        logger.exception("Auto-radar job failed: %s", exc)
    try:
        await send_renewal_reminders(bot)
    except Exception as exc:  # noqa: BLE001 - scheduler must survive any failure
        logger.exception("Renewal reminder job failed: %s", exc)


# --- Admin VIP grant ------------------------------------------------------------


@router.message(Command("vip"))
async def cmd_vip(message: Message, bot: Bot) -> None:
    """Admin-only: /vip <user_id> [days] grants or extends a subscription."""
    is_admin_chat = str(message.chat.id) == str(ADMIN_CHAT_ID)
    is_admin_user = message.from_user is not None and (
        message.from_user.id in ADMIN_IDS
        or str(message.from_user.id) == str(ADMIN_CHAT_ID)
    )
    if not (is_admin_chat or is_admin_user):
        await message.answer("Команда доступна только администратору.")
        return

    parts = (message.text or "").split()
    if len(parts) < 2 or not parts[1].isdigit():
        await message.answer("Использование: /vip <user_id> [days]")
        return
    days = (
        int(parts[2])
        if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) > 0
        else SUBSCRIPTION_DAYS
    )
    target_id = int(parts[1])
    await db.get_or_create_user(target_id, None)
    sub_until = await db.grant_subscription(target_id, days)
    date_text = sub_until.strftime("%d.%m.%Y")
    try:
        await bot.send_message(
            target_id,
            f"💎 Администратор активировал вам подписку WorkScope на {days} дней "
            f"(до {date_text}).\n\n"
            f"До {SUBSCRIPTION_DAILY_LIMIT} поисков в день и авто-радар в 10:00 МСК.",
            reply_markup=main_menu_keyboard(),
        )
        notified = True
    except Exception as exc:  # noqa: BLE001 - DB grant succeeded regardless
        logger.warning("Could not notify VIP user %s: %s", target_id, exc)
        notified = False
    await message.answer(
        f"✅ Пользователю {target_id} продлена подписка на {days} дней (до {date_text})."
        + ("" if notified else "\n⚠️ Не удалось отправить уведомление пользователю.")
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
