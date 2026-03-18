# client for the mock internal merchant risk api

import logging
import time
from typing import Optional

import httpx
from pydantic import ValidationError

from ingestion.schemas import MockAPIResponse

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF = 0.5  # seconds; doubles each retry


def fetch_merchant_risk(base_url: str, merchant_id: str, timeout: float = 10.0) -> Optional[dict]:
    """fetch + validate risk data for one merchant"""
    url = f"{base_url}/merchants/{merchant_id}"

    for attempt in range(MAX_RETRIES):
        try:
            resp = httpx.get(url, timeout=timeout)
            resp.raise_for_status()
            validated = MockAPIResponse(**resp.json())
            return validated.model_dump()
        except httpx.HTTPStatusError as e:
            # Don't retry 4xx — those won't fix themselves
            if e.response.status_code < 500:
                logger.warning("API %d for %s: %s", e.response.status_code, merchant_id, e)
                return None
            logger.warning("API 5xx for %s (attempt %d/%d): %s", merchant_id, attempt + 1, MAX_RETRIES, e)
        except httpx.RequestError as e:
            logger.warning("API connection error for %s (attempt %d/%d): %s",
                           merchant_id, attempt + 1, MAX_RETRIES, e)
        except ValidationError as e:
            logger.warning("API response validation failed for %s: %s", merchant_id, e)
            return None  # bad data won't fix on retry

        if attempt < MAX_RETRIES - 1:
            wait = RETRY_BACKOFF * (2 ** attempt)
            logger.debug("Retrying %s in %.1fs", merchant_id, wait)
            time.sleep(wait)

    logger.error("All %d retries exhausted for %s", MAX_RETRIES, merchant_id)
    return None


def fetch_all_merchants_risk(base_url: str, merchant_ids: list[str]) -> tuple[list[dict], list[str]]:
    """fetch risk data for all merchants. returns (results, failed_ids)"""
    logger.info("Fetching risk data for %d merchants from %s", len(merchant_ids), base_url)
    results, failed = [], []
    for mid in merchant_ids:
        record = fetch_merchant_risk(base_url, mid)
        if record:
            results.append(record)
        else:
            failed.append(mid)

    logger.info("API fetch: %d OK, %d failed", len(results), len(failed))
    return results, failed
