# merge all ingested sources into one row per merchant

import logging
from typing import Optional

import pandas as pd

from ingestion.schemas import PDFExtraction, ScrapedData

logger = logging.getLogger(__name__)


def collate(
    merchants_df: pd.DataFrame,
    api_records: list[dict],
    country_enrichments: dict[str, Optional[dict]],
    pdf_extraction: Optional[PDFExtraction],
    scraped_data: Optional[ScrapedData],
) -> pd.DataFrame:
    """merge csv + api + country + pdf + scrape into one dataframe"""
    logger.info("Collating %d merchants", len(merchants_df))
    df = merchants_df.copy()

    # mock api data
    if api_records:
        api_df = pd.json_normalize(api_records, sep="_")
        api_df = api_df.rename(columns={
            "internal_risk_flag": "api_risk_flag",
            "transaction_summary_last_30d_volume": "api_last_30d_volume",
            "transaction_summary_last_30d_txn_count": "api_last_30d_txn_count",
            "transaction_summary_avg_ticket_size": "api_avg_ticket_size",
            "last_review_date": "api_last_review_date",
        })
        df = df.merge(api_df, on="merchant_id", how="left")
        logger.info("Merged API data (%d cols added)", len(api_df.columns) - 1)
    else:
        logger.warning("No API records to merge")

    # country enrichment
    if country_enrichments:
        def _enrich(row):
            info = country_enrichments.get(row["country"])
            if info:
                return pd.Series({
                    "region": info.get("region"),
                    "subregion": info.get("subregion"),
                    "population": info.get("population"),
                    "country_code": info.get("cca2"),
                })
            return pd.Series({"region": None, "subregion": None, "population": None, "country_code": None})

        enriched = df.apply(_enrich, axis=1)
        df = pd.concat([df, enriched], axis=1)
        logger.info("Merged country enrichment for %d countries",
                     sum(1 for v in country_enrichments.values() if v))
    else:
        logger.warning("No country enrichments")

    # pdf — match on reg number
    if pdf_extraction:
        mask = df["registration_number"] == pdf_extraction.registration_number
        if mask.any():
            df.loc[mask, "pdf_volume_band"] = pdf_extraction.volume_band
            df.loc[mask, "pdf_internal_flag"] = pdf_extraction.internal_flag
            df.loc[mask, "pdf_key_terms"] = pdf_extraction.key_terms
            logger.info("Merged PDF data for reg=%s", pdf_extraction.registration_number)
        else:
            logger.info("PDF didn't match any merchant by reg number — stored as context only")
        df.attrs["pdf_raw_text"] = pdf_extraction.raw_text
    else:
        logger.warning("No PDF extraction")

    # scraped data — portfolio level, not per merchant
    if scraped_data:
        df.attrs["scraped_value_props"] = scraped_data.value_propositions
        df.attrs["scraped_partners"] = scraped_data.partner_names
        df.attrs["scraped_stats"] = scraped_data.public_stats
        logger.info("Attached scrape data as portfolio metadata")
    else:
        logger.warning("No scraped data")

    logger.info("Collation done: %d rows x %d cols", len(df), len(df.columns))
    return df
