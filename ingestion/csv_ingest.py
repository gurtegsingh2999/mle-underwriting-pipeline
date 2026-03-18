# load and validate merchants.csv row by row

import logging
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from ingestion.schemas import MerchantRow

logger = logging.getLogger(__name__)


def load_merchants_csv(path: Path) -> tuple[pd.DataFrame, list[dict]]:
    """returns (valid_df, list_of_errors) — bad rows get logged not silently dropped"""
    logger.info("Loading CSV from %s", path)
    raw_df = pd.read_csv(path)
    logger.info("Loaded %d raw rows", len(raw_df))

    valid_rows = []
    errors = []

    for idx, row in raw_df.iterrows():
        try:
            validated = MerchantRow(**row.to_dict())
            valid_rows.append(validated.model_dump())
        except ValidationError as e:
            mid = row.get("merchant_id", f"row_{idx}")
            logger.warning("Validation failed for %s: %s", mid, e)
            errors.append({"row_index": idx, "merchant_id": mid, "error": str(e)})

    valid_df = pd.DataFrame(valid_rows)
    logger.info("CSV validation done: %d valid, %d rejected", len(valid_df), len(errors))
    return valid_df, errors
