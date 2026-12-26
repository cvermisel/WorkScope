"""Database layer built on top of an asyncpg connection pool.

Tables are auto-created on startup so the bot can run against a fresh
PostgreSQL instance without manual migrations.
"""

import json
import logging
from datetime import datetime
from typing import Any, Optional

import asyncpg

from config import DAILY_SEARCH_LIMIT, DATABASE_URL, DEFAULT_FREE_SEARCHES

logger = logging.getLogger(__name__)

# Module level pool, created in init_db() and reused by every helper below.
_pool: Optional[asyncpg.Pool] = None


def get_pool() -> asyncpg.Pool:
    """Return the initialized pool or raise if init_db() was not called."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Call init_db() first.")
    return _pool


async def init_db() -> None:
    """Create the connection pool and ensure the required tables exist."""
    global _pool
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set.")

    _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=10)

    async with _pool.acquire() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id BIGINT PRIMARY KEY,
                username TEXT,
                free_searches_left INT DEFAULT 2,
                sub_until TIMESTAMP NULL,
                referrals_count INT DEFAULT 0,
                daily_searches_used INT DEFAULT 0,
                daily_reset_date TEXT DEFAULT (NOW() AT TIME ZONE 'UTC')::date::text,
                created_at TIMESTAMP DEFAULT NOW()
            );
            """
        )
        # Safe migration for databases created before the Pro daily cap existed.
        await conn.execute(
            """
            ALTER TABLE users
                ADD COLUMN IF NOT EXISTS daily_searches_used INT DEFAULT 0,
                ADD COLUMN IF NOT EXISTS daily_reset_date TEXT
                    DEFAULT (NOW() AT TIME ZONE 'UTC')::date::text;
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS searches (
                id SERIAL PRIMARY KEY,
                user_id BIGINT REFERENCES users(user_id),
                raw_query TEXT,
                parsed_filters JSONB,
                created_at TIMESTAMP DEFAULT NOW()
            );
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
            # Keep the stored username in sync when it changed.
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


async def apply_referral(referrer_id: int, new_user_id: int) -> bool:
    """Credit a referral to the referrer.

    Rewards the referrer with +1 referrals_count and +1 free search. Returns
    True when the referrer exists and was credited. The caller is responsible
    for only invoking this once per newly created user, which guarantees the
    reward is granted a single time per invited friend.
    """
    if referrer_id == new_user_id:
        return False

    pool = get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            """
            UPDATE users
            SET referrals_count = referrals_count + 1,
                free_searches_left = free_searches_left + 1
            WHERE user_id = $1;
            """,
            referrer_id,
        )
    credited = result.endswith("1")
    if credited:
        logger.info("Referral %s -> %s credited.", new_user_id, referrer_id)
    return credited


async def deduct_free_search(user_id: int) -> None:
    """Decrement the free search counter, never going below zero."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE users
            SET free_searches_left = GREATEST(free_searches_left - 1, 0)
            WHERE user_id = $1;
            """,
            user_id,
        )


def _utc_today() -> str:
    """Return the current UTC date as an ISO ``YYYY-MM-DD`` string."""
    return datetime.utcnow().strftime("%Y-%m-%d")


async def get_daily_used(user_id: int) -> int:
    """Return the number of Pro searches used today (0 if the day rolled over)."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT daily_searches_used, daily_reset_date FROM users WHERE user_id = $1;",
            user_id,
        )
    if row is None or row["daily_reset_date"] != _utc_today():
        return 0
    return int(row["daily_searches_used"] or 0)


async def consume_daily_search(user_id: int) -> bool:
    """Count one Pro search against the daily cap, resetting at 00:00 UTC.

    Atomically resets the counter when the stored date is stale, then allows the
    search only while the user is below ``DAILY_SEARCH_LIMIT``. Returns True when
    the search was allowed and counted, False when the daily cap is reached.
    """
    today = _utc_today()
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            UPDATE users
            SET daily_searches_used =
                    CASE WHEN daily_reset_date IS DISTINCT FROM $2
                         THEN 1 ELSE daily_searches_used + 1 END,
                daily_reset_date = $2
            WHERE user_id = $1
              AND (daily_reset_date IS DISTINCT FROM $2
                   OR daily_searches_used < $3)
            RETURNING daily_searches_used;
            """,
            user_id,
            today,
            DAILY_SEARCH_LIMIT,
        )
    if row is not None:
        return True
    logger.info("Daily Pro search limit reached for user %s.", user_id)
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


def has_active_subscription(user: Optional[asyncpg.Record]) -> bool:
    """Return True when the user has a subscription that is still valid."""
    if user is None:
        return False
    sub_until = user["sub_until"]
    return sub_until is not None and sub_until > datetime.utcnow()
