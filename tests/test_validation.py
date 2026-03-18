# schema validation tests

import pytest
from pydantic import ValidationError

from ingestion.schemas import (
    MerchantRow, MockAPIResponse, TransactionSummarySchema,
    CountryEnrichment, ScrapedData,
)


class TestMerchantRow:

    def test_valid(self):
        row = MerchantRow(
            merchant_id="M001", name="Test", country="United Kingdom",
            registration_number="09446239", monthly_volume=125000,
            dispute_count=2, transaction_count=3420,
        )
        assert row.merchant_id == "M001"

    def test_optional_registration(self):
        row = MerchantRow(
            merchant_id="M002", name="US Merchant", country="United States",
            registration_number="", monthly_volume=89000,
            dispute_count=5, transaction_count=2100,
        )
        assert row.registration_number is None

    def test_bad_merchant_id(self):
        with pytest.raises(ValidationError):
            MerchantRow(merchant_id="INVALID", name="Bad", country="UK",
                        monthly_volume=1000, dispute_count=0, transaction_count=100)

    def test_negative_volume(self):
        with pytest.raises(ValidationError):
            MerchantRow(merchant_id="M001", name="Neg", country="UK",
                        monthly_volume=-1000, dispute_count=0, transaction_count=100)

    def test_zero_transactions(self):
        with pytest.raises(ValidationError):
            MerchantRow(merchant_id="M001", name="Zero", country="UK",
                        monthly_volume=1000, dispute_count=0, transaction_count=0)

    def test_negative_disputes(self):
        with pytest.raises(ValidationError):
            MerchantRow(merchant_id="M001", name="Neg", country="UK",
                        monthly_volume=1000, dispute_count=-1, transaction_count=100)

    def test_empty_name(self):
        with pytest.raises(ValidationError):
            MerchantRow(merchant_id="M001", name="", country="UK",
                        monthly_volume=1000, dispute_count=0, transaction_count=100)


class TestMockAPIResponse:

    def test_valid(self):
        resp = MockAPIResponse(
            merchant_id="M001", internal_risk_flag="low",
            transaction_summary=TransactionSummarySchema(
                last_30d_volume=125000, last_30d_txn_count=3420, avg_ticket_size=36.55),
            last_review_date="2025-01-15",
        )
        assert resp.internal_risk_flag == "low"

    def test_bad_risk_flag(self):
        with pytest.raises(ValidationError):
            MockAPIResponse(
                merchant_id="M001", internal_risk_flag="critical",
                transaction_summary=TransactionSummarySchema(
                    last_30d_volume=100, last_30d_txn_count=10, avg_ticket_size=10.0),
            )

    def test_negative_volume(self):
        with pytest.raises(ValidationError):
            MockAPIResponse(
                merchant_id="M001", internal_risk_flag="low",
                transaction_summary=TransactionSummarySchema(
                    last_30d_volume=-100, last_30d_txn_count=10, avg_ticket_size=10.0),
            )


class TestCountryEnrichment:

    def test_full(self):
        e = CountryEnrichment(country_name="United Kingdom", region="Europe",
                              subregion="Northern Europe", population=67886011, cca2="GB")
        assert e.region == "Europe"

    def test_minimal(self):
        e = CountryEnrichment(country_name="Unknown")
        assert e.region is None


class TestScrapedData:

    def test_empty(self):
        s = ScrapedData(url="https://example.com")
        assert s.value_propositions == []

    def test_populated(self):
        s = ScrapedData(url="https://claritypay.com",
                        value_propositions=["Pay over time"],
                        partner_names=["Partner A"],
                        public_stats={"merchants": "1900+"})
        assert len(s.value_propositions) == 1
