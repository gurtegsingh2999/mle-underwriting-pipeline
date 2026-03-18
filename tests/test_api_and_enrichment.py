# api client retry + country enrichment tests

import pytest
from unittest.mock import patch, MagicMock
import httpx

from ingestion.api_client import fetch_merchant_risk, fetch_all_merchants_risk
from ingestion.rest_countries import fetch_country_info, _cache


class TestAPIClientRetries:

    def test_success_first_try(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "merchant_id": "M001", "internal_risk_flag": "low",
            "transaction_summary": {"last_30d_volume": 100000, "last_30d_txn_count": 3000, "avg_ticket_size": 33.0},
            "last_review_date": "2025-01-01",
        }

        with patch("ingestion.api_client.httpx.get", return_value=mock_resp):
            result = fetch_merchant_risk("http://fake", "M001")
        assert result is not None
        assert result["merchant_id"] == "M001"

    def test_404_no_retry(self):
        """4xx errors shouldn't be retried."""
        error_resp = MagicMock()
        error_resp.status_code = 404
        exc = httpx.HTTPStatusError("not found", request=MagicMock(), response=error_resp)

        with patch("ingestion.api_client.httpx.get", side_effect=exc) as mock_get:
            result = fetch_merchant_risk("http://fake", "M099")
        assert result is None
        assert mock_get.call_count == 1  # no retries

    def test_500_retried(self):
        """5xx should trigger retries."""
        error_resp = MagicMock()
        error_resp.status_code = 500
        exc = httpx.HTTPStatusError("server error", request=MagicMock(), response=error_resp)

        with patch("ingestion.api_client.httpx.get", side_effect=exc) as mock_get:
            with patch("ingestion.api_client.time.sleep"):  # skip actual sleep
                result = fetch_merchant_risk("http://fake", "M001")
        assert result is None
        assert mock_get.call_count == 3  # retried MAX_RETRIES times

    def test_connection_error_retried(self):
        exc = httpx.ConnectError("connection refused")

        with patch("ingestion.api_client.httpx.get", side_effect=exc) as mock_get:
            with patch("ingestion.api_client.time.sleep"):
                result = fetch_merchant_risk("http://fake", "M001")
        assert result is None
        assert mock_get.call_count == 3

    def test_validation_error_no_retry(self):
        """Bad data won't fix itself on retry."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"merchant_id": "INVALID", "internal_risk_flag": "bad"}

        with patch("ingestion.api_client.httpx.get", return_value=mock_resp) as mock_get:
            result = fetch_merchant_risk("http://fake", "M001")
        assert result is None
        assert mock_get.call_count == 1

    def test_fetch_all_counts(self):
        """fetch_all should partition into results + failed."""
        def _side_effect(base, mid, **kw):
            if mid == "M001":
                return {"merchant_id": "M001", "internal_risk_flag": "low",
                        "transaction_summary": {"last_30d_volume": 1, "last_30d_txn_count": 1, "avg_ticket_size": 1},
                        "last_review_date": None}
            return None

        with patch("ingestion.api_client.fetch_merchant_risk", side_effect=_side_effect):
            results, failed = fetch_all_merchants_risk("http://fake", ["M001", "M002"])
        assert len(results) == 1
        assert failed == ["M002"]


class TestRESTCountriesCache:

    def setup_method(self):
        _cache.clear()

    def test_cache_hit(self):
        """Second call for same country should hit cache, not network."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = [{"name": {"common": "Germany"}, "region": "Europe",
                                         "subregion": "Western Europe", "population": 83000000, "cca2": "DE"}]

        with patch("ingestion.rest_countries.httpx.get", return_value=mock_resp) as mock_get:
            r1 = fetch_country_info("http://fake", "Germany")
            r2 = fetch_country_info("http://fake", "Germany")

        assert r1 is not None
        assert r2 is r1  # same object from cache
        assert mock_get.call_count == 1  # only one network call
