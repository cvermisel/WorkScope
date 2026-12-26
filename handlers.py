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
from config import ADMIN_IDS, MAX_CANDIDATES, SUBSCRIPTION_PRICE_RUB
from parsers import aggregator
from parsers.common import source_badge

logger = logging.getLogger(__name__)

router = Router(name="workscope")


class SearchStates(StatesGroup):
    """FSM states for the 4-step guided candidate search form."""

    waiting_city = State()
    waiting_role = State()
    waiting_salary = State()
    waiting_requirements = State()


# Quick-pick options for each step (a user can always type a custom value too).
CITY_OPTIONS: list[str] = [
    "Москва",
    "Санкт-Петербург",
    "Иркутск",
    "Новосибирск",
    "Екатеринбург",
]
ROLE_OPTIONS: list[str] = [
    "Бариста",
    "Продавец-кассир",
    "Менеджер по продажам",
    "Администратор",
    "Курьер",
]
# Label -> maximum salary in RUB (None means "any budget").
SALARY_OPTIONS: list[tuple[str, int | None]] = [
    ("До 45 000 ₽", 45000),
    ("До 65 000 ₽", 65000),
    ("До 90 000 ₽", 90000),
    ("До 130 000 ₽", 130000),
    ("Не важно", None),
]

CITY_QUESTION = "📍 Шаг 1/4. В каком городе ищем сотрудника?"
ROLE_QUESTION = "💼 Шаг 2/4. На какую должность ищем кандидата?"
SALARY_QUESTION = "💰 Шаг 3/4. Укажите максимальный бюджет по зарплате:"
REQUIREMENTS_QUESTION = (
    "📋 Шаг 4/4. Укажите конкретные требования к опыту или стоп-факторы "
    "(например: опыт от 1 года, без смены работы каждые 2 месяца):"
)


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


def _choice_keyboard(
    prefix: str, options: list[tuple[str, str]]
) -> InlineKeyboardMarkup:
    """Two-column keyboard of quick options with a trailing cancel row."""
    rows: list[list[InlineKeyboardButton]] = []
    row: list[InlineKeyboardButton] = []
    for label, value in options:
        row.append(
            InlineKeyboardButton(text=label, callback_data=f"{prefix}:{value}")
        )
        if len(row) == 2:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton(text="❌ Отмена", callback_data="main_menu")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def city_keyboard() -> InlineKeyboardMarkup:
    """Quick city choices for step 1 (plus 'Cancel')."""
    return _choice_keyboard("city", [(city, city) for city in CITY_OPTIONS])


def role_keyboard() -> InlineKeyboardMarkup:
    """Quick role choices for step 2 (plus 'Cancel')."""
    return _choice_keyboard("role", [(role, role) for role in ROLE_OPTIONS])


def salary_keyboard() -> InlineKeyboardMarkup:
    """Quick salary-budget choices for step 3 (plus 'Cancel')."""
    options = [
        (label, "any" if value is None else str(value))
        for label, value in SALARY_OPTIONS
    ]
    return _choice_keyboard("salary", options)


def requirements_keyboard() -> InlineKeyboardMarkup:
    """Requirements step keyboard: skip-to-search plus 'Cancel'."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="⏭ Пропустить и запустить поиск",
                    callback_data="skip_requirements",
                )
            ],
            [InlineKeyboardButton(text="❌ Отмена", callback_data="main_menu")],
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
    requirements: Optional[str],
) -> dict[str, Any]:
    """Assemble canonical search filters from the 4-step form answers."""
    city = (city or "").strip()
    role = (role or "").strip()
    requirements = (requirements or "").strip()

    keywords = [role] if role else []
    must_have = [requirements] if requirements else []
    raw_text = ", ".join(part for part in (city, role, requirements) if part)

    return {
        "city": city or None,
        "keywords": keywords,
        "keywords_list": keywords,
        "salary_max": salary_max,
        "must_have": must_have,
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

    await state.set_state(SearchStates.waiting_city)
    await state.update_data(city=None, role=None, salary_max=None, requirements=None)
    await callback.message.answer(CITY_QUESTION, reply_markup=city_keyboard())
    await callback.answer()


# --- Step 1: city --------------------------------------------------------------


@router.callback_query(F.data.startswith("city:"))
async def cb_pick_city(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 1 answered via quick-pick; move on to the role."""
    city = callback.data.split(":", 1)[1].strip()
    await state.update_data(city=city)
    await state.set_state(SearchStates.waiting_role)
    await _show_step(callback, ROLE_QUESTION, role_keyboard())
    await callback.answer()


@router.message(SearchStates.waiting_city, F.text)
async def step_city_text(message: Message, state: FSMContext) -> None:
    """Step 1 answered with a custom city; move on to the role."""
    city = (message.text or "").strip()
    if not city:
        await message.answer(
            "Пожалуйста, выберите город кнопкой или напишите его текстом.",
            reply_markup=city_keyboard(),
        )
        return
    await state.update_data(city=city)
    await state.set_state(SearchStates.waiting_role)
    await message.answer(ROLE_QUESTION, reply_markup=role_keyboard())


@router.message(SearchStates.waiting_city, ~F.text)
async def step_city_non_text(message: Message) -> None:
    """Nudge the user when step 1 receives something other than text."""
    await message.answer(
        "Пожалуйста, выберите город кнопкой или напишите его текстом.",
        reply_markup=city_keyboard(),
    )


# --- Step 2: role --------------------------------------------------------------


@router.callback_query(F.data.startswith("role:"))
async def cb_pick_role(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 2 answered via quick-pick; move on to the salary budget."""
    role = callback.data.split(":", 1)[1].strip()
    await state.update_data(role=role)
    await state.set_state(SearchStates.waiting_salary)
    await _show_step(callback, SALARY_QUESTION, salary_keyboard())
    await callback.answer()


@router.message(SearchStates.waiting_role, F.text)
async def step_role_text(message: Message, state: FSMContext) -> None:
    """Step 2 answered with a custom role; move on to the salary budget."""
    role = (message.text or "").strip()
    if not role:
        await message.answer(
            "Пожалуйста, выберите должность кнопкой или напишите её текстом.",
            reply_markup=role_keyboard(),
        )
        return
    await state.update_data(role=role)
    await state.set_state(SearchStates.waiting_salary)
    await message.answer(SALARY_QUESTION, reply_markup=salary_keyboard())


@router.message(SearchStates.waiting_role, ~F.text)
async def step_role_non_text(message: Message) -> None:
    """Nudge the user when step 2 receives something other than text."""
    await message.answer(
        "Пожалуйста, выберите должность кнопкой или напишите её текстом.",
        reply_markup=role_keyboard(),
    )


# --- Step 3: salary ------------------------------------------------------------


@router.callback_query(F.data.startswith("salary:"))
async def cb_pick_salary(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 3 answered via quick-pick; move on to the requirements."""
    raw = callback.data.split(":", 1)[1].strip()
    salary_max = None if raw == "any" else _parse_salary(raw)
    await state.update_data(salary_max=salary_max)
    await state.set_state(SearchStates.waiting_requirements)
    await _show_step(callback, REQUIREMENTS_QUESTION, requirements_keyboard())
    await callback.answer()


@router.message(SearchStates.waiting_salary, F.text)
async def step_salary_text(message: Message, state: FSMContext) -> None:
    """Step 3 answered with a custom budget; move on to the requirements."""
    salary_max = _parse_salary(message.text or "")
    await state.update_data(salary_max=salary_max)
    await state.set_state(SearchStates.waiting_requirements)
    await message.answer(REQUIREMENTS_QUESTION, reply_markup=requirements_keyboard())


@router.message(SearchStates.waiting_salary, ~F.text)
async def step_salary_non_text(message: Message) -> None:
    """Nudge the user when step 3 receives something other than text."""
    await message.answer(
        "Пожалуйста, выберите бюджет кнопкой или введите сумму числом.",
        reply_markup=salary_keyboard(),
    )


# --- Step 4: requirements ------------------------------------------------------


@router.callback_query(F.data == "skip_requirements")
async def cb_skip_requirements(callback: CallbackQuery, state: FSMContext) -> None:
    """Step 4 skipped: run the search with the collected form data."""
    data = await state.get_data()
    await state.clear()
    filters = _build_filters(
        data.get("city"),
        data.get("role"),
        data.get("salary_max"),
        None,
    )
    await callback.answer()
    await _run_search(callback.message, callback.from_user.id, filters)


@router.message(SearchStates.waiting_requirements, F.text)
async def step_requirements_text(message: Message, state: FSMContext) -> None:
    """Step 4 answered with requirements; run the search."""
    requirements = (message.text or "").strip() or None
    data = await state.get_data()
    await state.clear()
    filters = _build_filters(
        data.get("city"),
        data.get("role"),
        data.get("salary_max"),
        requirements,
    )
    await _run_search(message, message.from_user.id, filters)


@router.message(SearchStates.waiting_requirements, ~F.text)
async def step_requirements_non_text(message: Message) -> None:
    """Nudge the user when step 4 receives something other than text."""
    await message.answer(
        "Пожалуйста, опишите требования текстом или нажмите "
        "«⏭ Пропустить и запустить поиск».",
        reply_markup=requirements_keyboard(),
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
    await db.log_search(user_id, filters.get("raw_text", ""), filters)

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
