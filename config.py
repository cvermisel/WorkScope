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

# --- LLM (OpenAI-compatible) ---
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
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
SERPER_API_KEY: str = os.getenv("SERPER_API_KEY", "").strip()

# --- Web server (Render Web Service) ---
PORT: int = int(os.getenv("PORT", "8080"))

# --- Admins (permanent unlimited searches) ---
ADMIN_IDS: set[int] = {6015309038}
for _admin in os.getenv("ADMIN_IDS", "").split(","):
    _admin = _admin.strip()
    if _admin.isdigit():
        ADMIN_IDS.add(int(_admin))

# --- Business rules ---
DEFAULT_FREE_SEARCHES: int = 2
SUBSCRIPTION_PRICE_RUB: int = 200
MIN_CANDIDATE_SCORE: int = 7
PARTIAL_CANDIDATE_SCORE: int = 5
MAX_CANDIDATES: int = 5
MAX_PARTIAL_CANDIDATES: int = 3
MAX_RAW_RESUMES: int = 25

# --- Telegram public job channels (curated, overridable via env) ---
_DEFAULT_TG_JOB_CHANNELS: list[str] = [
    # Irkutsk
    "rabota_v_irkutske",
    "irkutsk_job",
    "vacancy_irkutsk",
    # Moscow
    "rabota_msk",
    "job_moscow",
    "vacancy_msk",
    # Saint Petersburg
    "rabota_spb",
    "vacancy_spb",
    # Novosibirsk
    "rabota_novosibirsk",
    "job_novosibirsk",
    # Yekaterinburg
    "rabota_ekaterinburg",
    "job_ekaterinburg",
    # Kazan
    "rabota_kazan",
    "job_kazan",
    # Krasnodar
    "rabota_krasnodar",
    "job_krasnodar",
    # Industry verticals
    "horeca_rabota",
    "restoran_rabota",
    "retail_rabota",
    "office_rabota",
]
_tg_channels_env: str = os.getenv("TG_JOB_CHANNELS", "").strip()
TG_JOB_CHANNELS: list[str] = (
    [c.strip().lstrip("@") for c in _tg_channels_env.split(",") if c.strip()]
    if _tg_channels_env
    else _DEFAULT_TG_JOB_CHANNELS
)
