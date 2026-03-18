# collation tests

import pytest
import pandas as pd
from ingestion.schemas import PDFExtraction, ScrapedData
from collation.collate import collate


def _base_df():
    return pd.DataFrame({
        "merchant_id": ["M001", "M002"],
        "name": ["Foo Ltd", "Bar Inc"],
        "country": ["United Kingdom", "United States"],
        "registration_number": ["09446239", None],
        "monthly_volume": [125000.0, 89000.0],
        "dispute_count": [2, 5],
        "transaction_count": [3420, 2100],
    })


class TestCollation:

    def test_basic_merge(self):
        df = _base_df()
        api = [
            {"merchant_id": "M001", "internal_risk_flag": "low",
             "transaction_summary": {"last_30d_volume": 100000, "last_30d_txn_count": 3000, "avg_ticket_size": 33.0},
             "last_review_date": "2025-01-01"},
        ]
        result = collate(df, api, {}, None, None)
        assert "api_risk_flag" in result.columns
        assert result.loc[result["merchant_id"] == "M001", "api_risk_flag"].iloc[0] == "low"
        # M002 not in API -> should be NaN
        assert pd.isna(result.loc[result["merchant_id"] == "M002", "api_risk_flag"].iloc[0])

    def test_country_enrichment(self):
        df = _base_df()
        enrichments = {
            "United Kingdom": {"region": "Europe", "subregion": "Northern Europe", "population": 67000000, "cca2": "GB"},
            "United States": None,  # simulates failed lookup
        }
        result = collate(df, [], enrichments, None, None)
        assert result.loc[0, "region"] == "Europe"
        assert pd.isna(result.loc[1, "region"])

    def test_pdf_match_by_registration(self):
        df = _base_df()
        pdf = PDFExtraction(
            source_file="test.pdf", raw_text="Some text",
            registration_number="09446239", volume_band="50k-150k", internal_flag="medium",
        )
        result = collate(df, [], {}, pdf, None)
        assert result.loc[0, "pdf_volume_band"] == "50k-150k"
        assert result.attrs["pdf_raw_text"] == "Some text"

    def test_pdf_no_match(self):
        df = _base_df()
        pdf = PDFExtraction(
            source_file="test.pdf", raw_text="Text here",
            registration_number="99999999",
        )
        result = collate(df, [], {}, pdf, None)
        # Should still store raw text even if no merchant matched
        assert result.attrs["pdf_raw_text"] == "Text here"

    def test_scraped_data_attached(self):
        df = _base_df()
        scraped = ScrapedData(url="https://test.com", value_propositions=["Pay later"], public_stats={"merchants": "1000+"})
        result = collate(df, [], {}, None, scraped)
        assert result.attrs["scraped_value_props"] == ["Pay later"]
        assert result.attrs["scraped_stats"]["merchants"] == "1000+"

    def test_empty_inputs(self):
        df = _base_df()
        result = collate(df, [], {}, None, None)
        assert len(result) == 2
        assert "merchant_id" in result.columns
