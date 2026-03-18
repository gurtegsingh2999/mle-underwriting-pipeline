# llm report fallback tests

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from reporting.llm_report import generate_report, _build_prompt


def _dummy_df():
    return pd.DataFrame({
        "merchant_id": ["M001"], "name": ["Test"], "country": ["UK"],
        "monthly_volume": [100000.0], "dispute_rate": [0.001],
        "predicted_risk_proba": [0.1], "risk_band": ["low"],
    })


def _dummy_metrics():
    return {
        "logistic_regression": {"auc": 0.8, "coefficients": {"log_monthly_volume": 0.5}},
        "decision_tree": {"feature_importances": {"log_monthly_volume": 0.3}},
        "dataset": {"total_merchants": 1, "train_size": 1, "test_size": 0},
    }


def _dummy_portfolio():
    return {
        "total_merchants": 1, "risk_band_counts": {"low": 1},
        "risk_band_volume": {"low": 100000}, "total_monthly_volume": 100000,
        "total_expected_monthly_loss": 500, "expected_loss_rate": 0.005,
        "expected_high_risk_merchants": 0.1, "assumed_loss_rate": 0.05,
        "top_10_risky_merchants": [],
    }


class TestProviderFallback:

    def test_mock_provider_works(self, tmp_path):
        report = generate_report(
            _dummy_df(), _dummy_portfolio(), _dummy_metrics(),
            output_dir=tmp_path, provider="mock",
        )
        assert "Executive Summary" in report
        assert (tmp_path / "underwriting_report.md").exists()

    def test_empty_key_falls_back_to_mock(self, tmp_path):
        """Setting provider=anthropic but no key should fall back to mock."""
        report = generate_report(
            _dummy_df(), _dummy_portfolio(), _dummy_metrics(),
            output_dir=tmp_path, provider="anthropic", api_key="",
        )
        assert "Executive Summary" in report  # mock report was generated

    def test_unknown_provider_falls_back_to_mock(self, tmp_path):
        """unknown provider should fail gracefully and fall back to mock"""
        report = generate_report(
            _dummy_df(), _dummy_portfolio(), _dummy_metrics(),
            output_dir=tmp_path, provider="fake_provider", api_key="sk-test",
        )
        assert "Executive Summary" in report

    def test_build_prompt_has_data(self):
        prompt = _build_prompt(_dummy_df(), _dummy_portfolio(), _dummy_metrics(), "pdf text", {"key": "val"})
        assert "100,000" in prompt  # volume formatted
        assert "pdf text" in prompt

    def test_report_written_to_disk(self, tmp_path):
        generate_report(
            _dummy_df(), _dummy_portfolio(), _dummy_metrics(),
            output_dir=tmp_path, provider="mock",
        )
        content = (tmp_path / "underwriting_report.md").read_text()
        assert len(content) > 100
