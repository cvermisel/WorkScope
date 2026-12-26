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
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

# --- hh.ru ---
HH_ACCESS_TOKEN: str = os.getenv("HH_ACCESS_TOKEN", "").strip()

# --- Web server (Render Web Service) ---
PORT: int = int(os.getenv("PORT", "8080"))

# --- Business rules ---
DEFAULT_FREE_SEARCHES: int = 2
SUBSCRIPTION_PRICE_RUB: int = 200
MIN_CANDIDATE_SCORE: int = 7
MAX_CANDIDATES: int = 5
MAX_RAW_RESUMES: int = 25
