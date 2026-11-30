"""
Central configuration
=====================
One place for constants, environment variables / secrets, and logging, so
modules don't hard-code settings or print to the console.

Environment variables (all optional):
    LOG_LEVEL       DEBUG | INFO | WARNING (default INFO)
    GEMINI_API_KEY  enables the Gemini-powered analyst
    GEMINI_MODEL    Gemini model id (default gemini-2.5-flash)

Secrets can also live in ``.streamlit/secrets.toml`` (git-ignored).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".model_cache"

# Data
HISTORY_START = "2000-01-01"      # long-term model uses the full history
LSTM_START = "2010-01-01"         # LSTMs train once the OVX risk series is mature
MARKET_TTL_SECONDS = 3600         # re-download prices at most hourly
NEWS_TTL_SECONDS = 1800           # re-fetch headlines at most every 30 minutes
NEWS_LIMIT = 15
HTTP_TIMEOUT_SECONDS = 8

# Input limits
MAX_HEADLINE_CHARS = 300
MAX_CHAT_CHARS = 500

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------
def get_secret(name: str, default: str = "") -> str:
    """Environment variable first, then .streamlit/secrets.toml. Never logged."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    secrets_files = [ROOT / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"]
    if any(p.exists() for p in secrets_files):
        try:
            import streamlit as st

            return str(st.secrets.get(name, default)).strip()
        except Exception:
            return default
    return default


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_configured = False


def _setup_logging():
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S"))
    app_logger = logging.getLogger("gc")
    app_logger.addHandler(handler)
    app_logger.setLevel(LOG_LEVEL)
    app_logger.propagate = False
    # Third-party libraries are chatty at INFO; keep only real problems.
    for noisy in ("yfinance", "urllib3", "peewee", "transformers", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    _setup_logging()
    return logging.getLogger(f"gc.{name}")


@contextmanager
def timed(logger: logging.Logger, label: str):
    """Logs how long a block took - used to profile the boot sequence."""
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("%s in %.2fs", label, time.perf_counter() - start)
