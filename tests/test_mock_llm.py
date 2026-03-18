# mock llm report tests

import pytest
import pandas as pd
import numpy as np

from reporting.mock_llm import generate_mock_report, _fmt_currency, _fmt_pct, _red_flags


@pytest.fixture
def sample_df():
    n = 10
    return pd.DataFrame({
        "merchant_id": [f"M{str(i).zfill(3)}" for i in range(1, n + 1)],
        "name": [f"Test Merchant {i}" for i in range(1, n + 1)],
        "country": ["UK", "US", "DE", "FR", "ES", "IT", "NL", "BE", "AT", "PT"],
        "monthly_volume": [125000, 89000, 210000, 78000, 45000,
                           98000, 320000, 67000, 34000, 52000],
        "dispute_rate": [0.0006, 0.0024, 0.0002, 0.0, 0.0025,
                         0.0019, 0.0004, 0.0005, 0.0, 0.0012],
        "predicted_risk_proba": [0.1, 0.87, 0.05, 0.02, 0.87,
                                  0.19, 0.08, 0.06, 0.01, 0.04],
        "risk_band": ["low", "high", "low", "low", "high",
                       "low", "low", "low", "low", "low"],
    })


@pytest.fixture
def sample_portfolio():
    return {
        "total_merchants": 10,
        "risk_band_counts": {"low": 8, "medium": 0, "high": 2},
        "risk_band_volume": {"low": 984000, "medium": 0, "high": 134000},
        "risk_band_avg_dispute_rate": {"low": 0.0004, "high": 0.0025},
        "expected_high_risk_merchants": 2.29,
        "total_monthly_volume": 1118000,
        "total_expected_monthly_loss": 5650.0,
        "expected_loss_rate": 0.005054,
        "assumed_loss_rate": 0.05,
        "top_10_risky_merchants": [
            {"merchant_id": "M002", "name": "MedSpa Wellness Co",
             "country": "US", "monthly_volume": 89000,
             "dispute_rate": 0.0024, "predicted_risk_proba": 0.87, "risk_band": "high"},
            {"merchant_id": "M005", "name": "LaseyAway Beauty",
             "country": "US", "monthly_volume": 45000,
             "dispute_rate": 0.0025, "predicted_risk_proba": 0.87, "risk_band": "high"},
        ],
    }


@pytest.fixture
def sample_metrics():
    return {
        "logistic_regression": {
            "auc": 0.95,
            "coefficients": {"log_monthly_volume": -0.29, "api_risk_flag_encoded": 0.49,
                             "api_avg_ticket_size": 0.19, "has_registration": 0.0, "region_encoded": 0.71},
        },
        "decision_tree": {
            "feature_importances": {"log_monthly_volume": 0.15, "api_risk_flag_encoded": 0.10,
                                     "api_avg_ticket_size": 0.05, "has_registration": 0.03, "region_encoded": 0.02},
        },
        "dataset": {"total_merchants": 10, "train_size": 7, "test_size": 3,
                     "target_distribution": {0: 8, 1: 2}},
    }


class TestFormatters:
    def test_currency(self):
        assert _fmt_currency(4382000) == "$4,382,000"
        assert _fmt_currency(0) == "$0"

    def test_percent(self):
        assert _fmt_pct(0.05) == "5.00%"
        assert _fmt_pct(0.05, 0) == "5%"


class TestFullReport:

    def test_not_empty(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(sample_df, sample_portfolio, sample_metrics)
        assert len(report) > 500

    def test_all_sections(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(sample_df, sample_portfolio, sample_metrics)
        for i in range(1, 7):
            assert f"## {i}." in report

    def test_real_numbers(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(sample_df, sample_portfolio, sample_metrics)
        assert "$1,118,000" in report
        assert "10 merchants" in report

    def test_merchant_names(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(sample_df, sample_portfolio, sample_metrics)
        assert "MedSpa Wellness" in report
        assert "LaseyAway" in report

    def test_with_pdf_text(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(sample_df, sample_portfolio, sample_metrics,
                                       pdf_text="Merchant: Sample Ltd.")
        assert "Sample Ltd" in report

    def test_with_scraped(self, sample_df, sample_portfolio, sample_metrics):
        report = generate_mock_report(
            sample_df, sample_portfolio, sample_metrics,
            scraped_data={"value_propositions": ["Pay over time"], "partners": ["A"], "stats": {}},
        )
        assert "Value props: 1" in report

    def test_empty_portfolio(self, sample_df, sample_metrics):
        empty = {
            "total_merchants": 0, "risk_band_counts": {}, "risk_band_volume": {},
            "total_monthly_volume": 0, "total_expected_monthly_loss": 0,
            "expected_loss_rate": 0, "expected_high_risk_merchants": 0,
            "assumed_loss_rate": 0.05, "top_10_risky_merchants": [],
        }
        report = generate_mock_report(sample_df, empty, sample_metrics)
        assert "Executive Summary" in report


class TestSections:
    def test_red_flags_empty(self):
        assert "No merchants" in _red_flags({"top_10_risky_merchants": []})

    def test_red_flags_populated(self, sample_portfolio):
        result = _red_flags(sample_portfolio)
        assert "MedSpa" in result
        assert "M002" in result
