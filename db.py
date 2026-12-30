"""Database layer built on top of an asyncpg connection pool.

Tables are auto-created and migrated on startup so the bot can run against a
fresh PostgreSQL instance without manual migrations. All state transitions that
grant a benefit (offer acknowledgement, subscription activation, quota usage,
radar deduplication, renewal reminders) are single atomic statements so repeated
webhooks or clicks can never double-charge or double-grant.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import asyncpg

from config import (
    DEFAULT_FREE_SEARCHES,
    FREE_SEARCH_LIMIT,
    SUBSCRIPTION_DAILY_LIMIT,
    SUBSCRIPTION_DAYS,
)

logger = logging.getLogger(__name__)

# Module level pool, created in init_db() and reused by every helper below.
_pool: Optional[asyncpg.Pool] = None


def _now_utc() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _as_utc(value: Any) -> Optional[datetime]:
    """Normalise a naive/aware DB timestamp to an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _utc_today() -> str:
    """Return the current UTC date as an ISO ``YYYY-MM-DD`` string."""
    return _now_utc().strftime("%Y-%m-%d")


def get_pool() -> asyncpg.Pool:
    """Return the initialized pool or raise if init_db() was not called."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Call init_db() first.")
    return _pool


async def init_db() -> None:
    """Create the connection pool and ensure all required tables exist."""
    global _pool
    from config import DATABASE_URL

    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set.")

    _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=10)

    async with _pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id BIGINT PRIMARY KEY,
                username TEXT,
                free_searches_left INT DEFAULT 1,
                free_searches_used INT NOT NULL DEFAULT 0,
                bonus_searches INT NOT NULL DEFAULT 0,
                offer_shown BOOLEAN NOT NULL DEFAULT FALSE,
                sub_until TIMESTAMPTZ NULL,
                referrals_count INT DEFAULT 0,
                daily_searches_count INT NOT NULL DEFAULT 0,
                daily_reset_date TEXT
                    DEFAULT (NOW() AT TIME ZONE 'UTC')::date::text,
                renewal_reminded_at TIMESTAMPTZ NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        # Safe migrations for databases created by earlier versions.
        await conn.execute(
            """
            ALTER TABLE users
                ADD COLUMN IF NOT EXISTS free_searches_left INT DEFAULT 1,
                ADD COLUMN IF NOT EXISTS free_searches_used INT NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS bonus_searches INT NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS offer_shown BOOLEAN NOT NULL DEFAULT FALSE,
                ADD COLUMN IF NOT EXISTS sub_until TIMESTAMPTZ NULL,
                ADD COLUMN IF NOT EXISTS daily_searches_used INT DEFAULT 0,
                ADD COLUMN IF NOT EXISTS daily_searches_count INT NOT NULL DEFAULT 0,
                ADD COLUMN IF NOT EXISTS daily_reset_date TEXT
                    DEFAULT (NOW() AT TIME ZONE 'UTC')::date::text,
                ADD COLUMN IF NOT EXISTS renewal_reminded_at TIMESTAMPTZ NULL;
            ALTER TABLE users ALTER COLUMN sub_until TYPE TIMESTAMPTZ;
            ALTER TABLE users ALTER COLUMN created_at TYPE TIMESTAMPTZ;
            UPDATE users
               SET daily_searches_count = daily_searches_used
             WHERE daily_searches_count = 0 AND daily_searches_used > 0;
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS searches (
                id SERIAL PRIMARY KEY,
                user_id BIGINT REFERENCES users(user_id),
                raw_query TEXT,
                parsed_filters JSONB,
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS auto_radars (
                user_id BIGINT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                city TEXT NOT NULL DEFAULT '',
                role TEXT NOT NULL DEFAULT '',
                budget INT,
                experience BOOLEAN NOT NULL DEFAULT FALSE,
                active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sent_resumes (
                user_id BIGINT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                resume_url TEXT NOT NULL,
                sent_at TIMESTAMPTZ DEFAULT NOW(),
                PRIMARY KEY (user_id, resume_url)
            );
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS payments (
                order_id TEXT PRIMARY KEY,
                user_id BIGINT NOT NULL REFERENCES users(user_id),
                amount INT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                platega_tx_id TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                paid_at TIMESTAMPTZ NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS payments_tx_id_idx
                ON payments(platega_tx_id) WHERE platega_tx_id IS NOT NULL;
            """
        )

    logger.info("Database initialized and tables are ready.")


async def close_db() -> None:
    """Gracefully close the pool on shutdown."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("Database pool closed.")


# --- Users & public offer -------------------------------------------------------


async def get_or_create_user(
    user_id: int, username: Optional[str]
) -> tuple[asyncpg.Record, bool]:
    """Fetch the user record, creating it on first contact.

    Returns a tuple of (record, created) where `created` is True only when the
    user was inserted by this call.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM users WHERE user_id = $1;", user_id)
        if row is not None:
            if username and row["username"] != username:
                row = await conn.fetchrow(
                    "UPDATE users SET username = $2 WHERE user_id = $1 RETURNING *;",
                    user_id,
                    username,
                )
            return row, False

        row = await conn.fetchrow(
            """
            INSERT INTO users (user_id, username, free_searches_left)
            VALUES ($1, $2, $3)
            RETURNING *;
            """,
            user_id,
            username,
            DEFAULT_FREE_SEARCHES,
        )
        logger.info("Registered new user %s.", user_id)
        return row, True


async def get_user(user_id: int) -> Optional[asyncpg.Record]:
    """Return the user record or None if the user is unknown."""
    pool = get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchrow("SELECT * FROM users WHERE user_id = $1;", user_id)


async def mark_offer_shown(user_id: int) -> bool:
    """Atomically flip `offer_shown` once. True only for the very first call."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
               SET offer_shown = TRUE
             WHERE user_id = $1 AND offer_shown = FALSE
            RETURNING user_id;
            """,
            user_id,
        )
    return row is not None


def has_active_subscription(user: Optional[asyncpg.Record]) -> bool:
    """Return True when the user has a subscription that is still valid."""
    if user is None:
        return False
    sub_until = _as_utc(user["sub_until"])
    return sub_until is not None and sub_until > _now_utc()


def free_quota_remaining(user: Optional[asyncpg.Record]) -> int:
    """Remaining free + referral bonus searches for a non-subscriber."""
    if user is None:
        return 0
    used = int(user["free_searches_used"] or 0)
    bonus = int(user["bonus_searches"] or 0)
    return max(0, FREE_SEARCH_LIMIT - used) + max(0, bonus)


async def consume_non_subscriber_search(user_id: int) -> bool:
    """Use the single free search first, then any bonus searches.

    Atomic: returns False when the user has no quota left.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
               SET free_searches_used =
                       CASE WHEN free_searches_used < $2
                            THEN free_searches_used + 1
                            ELSE free_searches_used END,
                   bonus_searches =
                       CASE WHEN free_searches_used < $2
                            THEN bonus_searches
                            ELSE GREATEST(bonus_searches - 1, 0) END
             WHERE user_id = $1
               AND (free_searches_used < $2 OR bonus_searches > 0)
            RETURNING user_id;
            """,
            user_id,
            FREE_SEARCH_LIMIT,
        )
    return row is not None


async def deduct_free_search(user_id: int) -> None:
    """Legacy compat wrapper for consuming a non-subscriber search."""
    await consume_non_subscriber_search(user_id)


async def apply_referral(referrer_id: int, new_user_id: int) -> bool:
    """Credit a referral: +1 referrals_count and +1 bonus search, once per invite."""
    if referrer_id == new_user_id:
        return False

    pool = get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE users
               SET referrals_count = referrals_count + 1,
                   bonus_searches = bonus_searches + 1
             WHERE user_id = $1;
            """,
            referrer_id,
        )
    credited = result.endswith("1")
    if credited:
        logger.info("Referral %s -> %s credited.", new_user_id, referrer_id)
    return credited


# --- Daily search counter -------------------------------------------------------


async def get_daily_used(user_id: int) -> int:
    """Return the number of subscriber searches used today (0 if day rolled over)."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT daily_searches_count, daily_reset_date FROM users WHERE user_id = $1;",
            user_id,
        )
    if row is None or row["daily_reset_date"] != _utc_today():
        return 0
    return int(row["daily_searches_count"] or 0)


async def consume_daily_search(user_id: int) -> bool:
    """Count one subscriber search against SUBSCRIPTION_DAILY_LIMIT (00:00 UTC reset)."""
    today = _utc_today()
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
               SET daily_searches_count =
                       CASE WHEN daily_reset_date IS DISTINCT FROM $2
                            THEN 1 ELSE daily_searches_count + 1 END,
                   daily_reset_date = $2
             WHERE user_id = $1
               AND (daily_reset_date IS DISTINCT FROM $2
                    OR daily_searches_count < $3)
            RETURNING daily_searches_count;
            """,
            user_id,
            today,
            SUBSCRIPTION_DAILY_LIMIT,
        )
    if row is not None:
        return True
    logger.info("Daily subscriber search limit reached for user %s.", user_id)
    return False


async def log_search(
    user_id: int, raw_query: str, parsed_filters: dict[str, Any]
) -> None:
    """Persist a search request together with its parsed filters."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO searches (user_id, raw_query, parsed_filters)
            VALUES ($1, $2, $3);
            """,
            user_id,
            raw_query,
            json.dumps(parsed_filters, ensure_ascii=False),
        )


# --- Subscriptions & payments ---------------------------------------------------


async def grant_subscription(user_id: int, days: int = SUBSCRIPTION_DAYS) -> datetime:
    """Manually extend `sub_until` by `days` (never shortens an active period)."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
               SET sub_until = GREATEST(COALESCE(sub_until, NOW()), NOW())
                               + ($2 * INTERVAL '1 day')
             WHERE user_id = $1
            RETURNING sub_until;
            """,
            user_id,
            int(days),
        )
    if row is None:
        raise ValueError(f"Unknown user {user_id}")
    return _as_utc(row["sub_until"])


async def create_order(user_id: int, amount: int) -> str:
    """Create a pending payment order and return its opaque order_id."""
    order_id = uuid.uuid4().hex
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO payments (order_id, user_id, amount, status)
            VALUES ($1, $2, $3, 'pending');
            """,
            order_id,
            user_id,
            int(amount),
        )
    return order_id


async def get_order(order_id: str) -> Optional[asyncpg.Record]:
    """Return a payment order by its order_id."""
    pool = get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchrow(
            "SELECT * FROM payments WHERE order_id = $1;", order_id
        )


async def get_order_by_tx(platega_tx_id: str) -> Optional[asyncpg.Record]:
    """Return a payment order by the Platega transaction id."""
    pool = get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchrow(
            "SELECT * FROM payments WHERE platega_tx_id = $1;", platega_tx_id
        )


async def attach_platega_tx(order_id: str, platega_tx_id: str) -> None:
    """Link a created Platega transaction to its pending order."""
    if not platega_tx_id:
        return
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE payments
               SET platega_tx_id = $2
             WHERE order_id = $1 AND status = 'pending';
            """,
            order_id,
            platega_tx_id,
        )


async def mark_order_paid(
    order_id: str, platega_tx_id: Optional[str] = None
) -> Optional[int]:
    """Idempotently mark an order paid and extend the user's subscription.

    Returns the user_id ONLY when this call performed the pending -> paid
    transition; repeated calls (webhook retries, "Проверить оплату") return None
    and never extend `sub_until` twice.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """
                UPDATE payments
                   SET status = 'paid',
                       platega_tx_id = COALESCE($2, platega_tx_id),
                       paid_at = NOW()
                 WHERE order_id = $1 AND status = 'pending'
                RETURNING user_id;
                """,
                order_id,
                platega_tx_id or None,
            )
            if row is None:
                return None
            user_id = int(row["user_id"])
            await conn.execute(
                """
                UPDATE users
                   SET sub_until = GREATEST(COALESCE(sub_until, NOW()), NOW())
                                   + ($2 * INTERVAL '1 day')
                 WHERE user_id = $1;
                """,
                user_id,
                SUBSCRIPTION_DAYS,
            )
    logger.info("Payment %s confirmed: subscription extended for user %s.", order_id, user_id)
    return user_id


# --- Auto-radar & deduplication -------------------------------------------------


async def save_auto_radar(
    user_id: int,
    city: str,
    role: str,
    budget: Optional[int],
    experience: bool,
) -> None:
    """Create or replace the user's active daily auto-radar."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO auto_radars (user_id, city, role, budget, experience, active)
            VALUES ($1, $2, $3, $4, $5, TRUE)
            ON CONFLICT (user_id) DO UPDATE
               SET city = EXCLUDED.city,
                   role = EXCLUDED.role,
                   budget = EXCLUDED.budget,
                   experience = EXCLUDED.experience,
                   active = TRUE,
                   updated_at = NOW();
            """,
            user_id,
            city or "",
            role or "",
            budget,
            bool(experience),
        )


async def deactivate_auto_radar(user_id: int) -> None:
    """Turn off the user's auto-radar."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE auto_radars SET active = FALSE, updated_at = NOW() WHERE user_id = $1;",
            user_id,
        )


async def get_active_radars() -> list[dict[str, Any]]:
    """Return active radars belonging to users with a valid subscription."""
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT r.user_id, r.city, r.role, r.budget, r.experience
              FROM auto_radars r
              JOIN users u ON u.user_id = r.user_id
             WHERE r.active = TRUE AND u.sub_until > NOW();
            """
        )
    return [dict(row) for row in rows]


async def mark_resume_sent(user_id: int, resume_url: str) -> bool:
    """Atomically claim a resume URL for a user. True only if it is new."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO sent_resumes (user_id, resume_url)
            VALUES ($1, $2)
            ON CONFLICT (user_id, resume_url) DO NOTHING
            RETURNING user_id;
            """,
            user_id,
            resume_url,
        )
    return row is not None


async def claim_renewal_reminder(user_id: int, hours: int = 48) -> bool:
    """Atomically claim one renewal reminder for the current subscription period."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
               SET renewal_reminded_at = NOW()
             WHERE user_id = $1
               AND sub_until > NOW()
               AND sub_until <= NOW() + ($2 * INTERVAL '1 hour')
               AND (renewal_reminded_at IS NULL
                    OR renewal_reminded_at < sub_until - INTERVAL '2 days')
            RETURNING user_id;
            """,
            user_id,
            int(hours),
        )
    return row is not None


async def get_subscribers_expiring_soon(hours: int = 48) -> list[int]:
    """List active subscribers whose subscription expires within `hours`."""
    pool = get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT user_id FROM users
             WHERE sub_until > NOW()
               AND sub_until <= NOW() + ($1 * INTERVAL '1 hour')
               AND (renewal_reminded_at IS NULL
                    OR renewal_reminded_at < sub_until - INTERVAL '2 days');
            """,
            int(hours),
        )
    return [int(row["user_id"]) for row in rows]
