# csv + pdf ingestion tests

import pytest
import pandas as pd
from pathlib import Path

from ingestion.csv_ingest import load_merchants_csv
from ingestion.pdf_ingest import _extract_text_sync, _parse_structured_fields


class TestCSVIngestion:

    def test_load_valid_csv(self, tmp_path):
        csv = (
            "merchant_id,name,country,registration_number,monthly_volume,"
            "dispute_count,transaction_count\n"
            "M001,Test Merchant,UK,12345678,100000,2,3000\n"
            "M002,Another Merchant,US,,50000,0,1500\n"
        )
        path = tmp_path / "test.csv"
        path.write_text(csv)

        df, errors = load_merchants_csv(path)
        assert len(df) == 2
        assert len(errors) == 0
        assert list(df.columns) == [
            "merchant_id", "name", "country", "registration_number",
            "monthly_volume", "dispute_count", "transaction_count",
        ]

    def test_invalid_rows_rejected(self, tmp_path):
        csv = (
            "merchant_id,name,country,registration_number,monthly_volume,"
            "dispute_count,transaction_count\n"
            "M001,Good Row,UK,,100000,2,3000\n"
            "INVALID,Bad ID,UK,,50000,0,1500\n"
        )
        path = tmp_path / "test.csv"
        path.write_text(csv)

        df, errors = load_merchants_csv(path)
        assert len(df) == 1
        assert len(errors) == 1
        assert "INVALID" in errors[0]["merchant_id"]

    def test_real_csv(self):
        """load the actual csv we were given"""
        csv_path = Path(__file__).parent.parent / "data" / "merchants.csv"
        if not csv_path.exists():
            pytest.skip("merchants.csv not found")

        df, errors = load_merchants_csv(csv_path)
        assert len(df) == 50
        assert len(errors) == 0


class TestPDFParsing:

    def test_parse_structured_fields(self):
        text = (
            "Merchant: Sample Merchant Ltd. Country: United Kingdom. "
            "Registration: 09446239. Monthly volume band: 50k-150k GBP.\n"
            "Section 2 - Key terms\n"
            "Standard BNPL terms apply. Settlement: T+2.\n"
            "Section 3 - Risk team notes\n"
            "Internal flag: medium."
        )
        fields = _parse_structured_fields(text)
        assert fields["merchant_name"] == "Sample Merchant Ltd"
        assert fields["country"] == "United Kingdom"
        assert fields["registration_number"] == "09446239"
        assert fields["volume_band"] == "50k-150k GBP"
        assert fields["internal_flag"] == "medium"

    def test_missing_fields_graceful(self):
        fields = _parse_structured_fields("Some random text with no structure")
        assert fields["merchant_name"] is None
        assert fields["country"] is None
