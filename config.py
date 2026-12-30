"""Application configuration.

Loads environment variables through python-dotenv and exposes typed constants
used across the project. Never import anything from the project here to avoid
circular dependencies.
"""

import os

from dotenv import load_dotenv

# Load variables from a local .env file if present.
load_dotenv()

# --- Telegram ---
BOT_TOKEN: str = os.getenv("BOT_TOKEN", "").strip()

# --- Database ---
DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()

def _split_keys(*raw_values: str) -> list[str]:
    """Parse comma/semicolon/whitespace-separated API keys, preserving order."""
    keys: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        for part in raw.replace(";", ",").replace("\n", ",").split(","):
            key = part.strip().strip('"').strip("'")
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


# --- LLM (OpenAI-compatible) ---
# Supports comma-separated keys in LLM_API_KEY and/or GROQ_API_KEYS for rotation.
LLM_API_KEYS: list[str] = _split_keys(
    os.getenv("LLM_API_KEY", ""), os.getenv("GROQ_API_KEYS", "")
)
LLM_API_KEY: str = LLM_API_KEYS[0] if LLM_API_KEYS else ""
# Trailing slashes are stripped so the client never builds "//chat/completions".
# Works with OpenAI, GitHub Models (https://models.github.ai/inference,
# model "openai/gpt-4o-mini") and Azure (https://models.inference.ai.azure.com).
LLM_BASE_URL: str = (
    os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
)
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

# --- hh.ru ---
HH_ACCESS_TOKEN: str = os.getenv("HH_ACCESS_TOKEN", "").strip()
# Mandatory descriptive header required by the HH API to avoid 403 responses.
HH_USER_AGENT: str = os.getenv(
    "HH_USER_AGENT", "WorkScope/1.0 (support@workscope.local)"
).strip()

# --- Public search index (optional) ---
# Supports comma-separated keys in SERPER_API_KEY and/or SERPER_API_KEYS for rotation.
SERPER_API_KEYS: list[str] = _split_keys(
    os.getenv("SERPER_API_KEY", ""), os.getenv("SERPER_API_KEYS", "")
)
SERPER_API_KEY: str = SERPER_API_KEYS[0] if SERPER_API_KEYS else ""

# --- Web server (Render Web Service) ---
PORT: int = int(os.getenv("PORT", "8080"))

# --- Admins (permanent unlimited searches) ---
ADMIN_IDS: set[int] = {6015309038}
for _admin in os.getenv("ADMIN_IDS", "").split(","):
    _admin = _admin.strip()
    if _admin.isdigit():
        ADMIN_IDS.add(int(_admin))

# --- Support chat (admin receives user questions and replies via Telegram) ---
# Falls back to the first built-in admin ID so support works even if unset.
ADMIN_CHAT_ID: str = (
    os.getenv("ADMIN_CHAT_ID", "").strip() or str(next(iter(ADMIN_IDS)))
)

# --- Business rules ---
DEFAULT_FREE_SEARCHES: int = 2
SUBSCRIPTION_PRICE_RUB: int = 199
# Generous anti-abuse cap for active Pro subscribers, reset daily at 00:00 UTC.
DAILY_SEARCH_LIMIT: int = 45
# Candidates below this score are unrelated and never shown (incl. score-1).
PARTIAL_CANDIDATE_SCORE: int = 5
# Strict final shortlist: only the Top 4 best vetted candidates are returned.
MAX_CANDIDATES: int = 4
MAX_RAW_RESUMES: int = 25
