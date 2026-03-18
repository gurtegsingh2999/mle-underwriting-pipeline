# paths, urls, thresholds etc
# everything configurable lives here so its not scattered around

import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# load .env if it exists (gitignored, never committed)
load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

# Each run gets its own output dir for idempotency.
# Set RUN_ID env var to replay a specific run, or leave blank for timestamp-based.
RUN_ID = os.environ.get("RUN_ID", datetime.now().strftime("%Y%m%d_%H%M%S"))
OUTPUT_DIR = PROJECT_ROOT / "output" / RUN_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# symlink output/latest -> this run for convenience
_latest = PROJECT_ROOT / "output" / "latest"
try:
    if _latest.is_symlink():
        _latest.unlink()
    _latest.symlink_to(OUTPUT_DIR)
except OSError:
    pass  # windows or permissions, not critical

MERCHANTS_CSV = DATA_DIR / "merchants.csv"
SAMPLE_PDF = DATA_DIR / "sample_merchant_summary.pdf"

# mock api
MOCK_API_HOST = "127.0.0.1"
MOCK_API_PORT = 8199
MOCK_API_BASE_URL = f"http://{MOCK_API_HOST}:{MOCK_API_PORT}"

REST_COUNTRIES_BASE = "https://restcountries.com/v3.1"

# scrape settings
CLARITYPAY_URL = "https://claritypay.com"
SCRAPE_USER_AGENT = "MLE-TakeHome-Bot/1.0 (educational; respectful)"
SCRAPE_DELAY_SECONDS = 1.0

# model stuff
HIGH_DISPUTE_RATE_THRESHOLD = 0.002  # roughly top quartile, needs calibrating with real data
RANDOM_SEED = 42
TEST_SIZE = 0.3

# 5% is a placeholder, youd calibrate from actual chargeback history
ASSUMED_LOSS_RATE = 0.05

# llm config - defaults to mock so you can run without any keys
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "mock")
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-4-20250514")

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
