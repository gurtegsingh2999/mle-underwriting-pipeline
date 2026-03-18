# enrich merchants with region/subregion/population from restcountries.com

import logging
import time
from typing import Optional

import httpx
from pydantic import ValidationError

from ingestion.schemas import CountryEnrichment

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
RETRY_BACKOFF = 1.0

# simple cache so we dont hit the api twice for the same country
_cache: dict[str, Optional[CountryEnrichment]] = {}


def fetch_country_info(base_url: str, country_name: str, timeout: float = 10.0) -> Optional[CountryEnrichment]:
    key = country_name.strip().lower()
    if key in _cache:
        return _cache[key]

    url = f"{base_url}/name/{country_name}"

    for attempt in range(MAX_RETRIES):
        try:
            resp = httpx.get(url, params={"fields": "name,region,subregion,population,cca2"}, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and len(data) > 0:
                entry = data[0]
                enrichment = CountryEnrichment(
                    country_name=entry.get("name", {}).get("common", country_name),
                    region=entry.get("region"),
                    subregion=entry.get("subregion"),
                    population=entry.get("population"),
                    cca2=entry.get("cca2"),
                )
                _cache[key] = enrichment
                return enrichment
            logger.warning("REST Countries returned empty list for '%s'", country_name)
            break  # empty response won't change on retry
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.info("Country not found in REST Countries: '%s'", country_name)
                break
            logger.warning("REST Countries %d for '%s' (attempt %d/%d)",
                           e.response.status_code, country_name, attempt + 1, MAX_RETRIES)
        except httpx.RequestError as e:
            logger.warning("REST Countries connection error for '%s' (attempt %d/%d): %s",
                           country_name, attempt + 1, MAX_RETRIES, e)
        except (ValidationError, KeyError, IndexError) as e:
            logger.warning("REST Countries parse error for '%s': %s", country_name, e)
            break  # bad data won't fix on retry

        if attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_BACKOFF * (2 ** attempt))

    _cache[key] = None
    return None


def enrich_countries(base_url: str, country_names: list[str], delay: float = 0.3) -> dict[str, Optional[dict]]:
    """enrich a list of country names. returns {name: dict or None}"""
    unique = sorted(set(country_names))
    logger.info("Enriching %d unique countries via REST Countries", len(unique))

    results: dict[str, Optional[dict]] = {}
    for name in unique:
        info = fetch_country_info(base_url, name)
        results[name] = info.model_dump() if info else None
        time.sleep(delay)  # be polite

    found = sum(1 for v in results.values() if v)
    logger.info("Country enrichment done: %d found, %d missing", found, len(unique) - found)
    return results
