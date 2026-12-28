"""
Central configuration
=====================
One place for constants, environment variables / secrets, and logging, so
modules don't hard-code settings or print to the console.

Environment variables (all optional):
    LOG_LEVEL       DEBUG | INFO | WARNING (default INFO)
    GEMINI_API_KEY  enables the Gemini-powered analyst
    GEMINI_MODEL    Gemini model id (default gemini-2.5-flash)
    GC_OFFLINE      1 starts the platform in offline demonstration mode

Secrets can also live in a git-ignored ``.env`` file in the project root.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLED_SNAPSHOT_DIR = ROOT / "data" / "snapshot"   # real data shipped with the project
SNAPSHOT_DIR = ROOT / ".cache" / "snapshot"         # last real download on this computer, used when offline
REFERENCE_DIR = ROOT / "data" / "reference"   # dated, sourced static reference data
ARTIFACT_DIR = ROOT / "artifacts"             # trained models and evaluation results

# Data
HISTORY_START = "2000-01-01"      # long-term model uses the full history
MARKET_TTL_SECONDS = 3600         # re-download prices at most hourly
NEWS_TTL_SECONDS = 1800           # re-fetch headlines at most every 30 minutes
NEWS_LIMIT = 40
HTTP_TIMEOUT_SECONDS = 8

# Input limits
MAX_HEADLINE_CHARS = 300
MAX_CHAT_CHARS = 500

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()


def ensure_snapshot() -> None:
    """Seeds this computer's snapshot from the one shipped with the project (first start only)."""
    if not (SNAPSHOT_DIR / "meta.json").exists() and BUNDLED_SNAPSHOT_DIR.exists():
        shutil.copytree(BUNDLED_SNAPSHOT_DIR, SNAPSHOT_DIR, dirs_exist_ok=True)


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------
def _read_env_file() -> dict[str, str]:
    path = ROOT / ".env"
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
             if "=" in line and not line.lstrip().startswith("#"))
    return {key.strip(): value.strip().strip("\"'") for key, value in pairs}


def get_secret(name: str, default: str = "") -> str:
    """Environment variable first, then the git-ignored .env file. Never logged."""
    return os.environ.get(name, "").strip() or _read_env_file().get(name, default)


# ---------------------------------------------------------------------------
# Offline demonstration mode
# ---------------------------------------------------------------------------
_offline = os.environ.get("GC_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def is_offline() -> bool:
    return _offline


def set_offline(value: bool) -> None:
    global _offline
    _offline = bool(value)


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
