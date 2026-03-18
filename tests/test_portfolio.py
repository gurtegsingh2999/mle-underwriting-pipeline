# portfolio aggregation tests

import pytest
import pandas as pd
import numpy as np
from model.portfolio import aggregate_portfolio


def _make_predictions_df(n=10):
    np.random.seed(42)
    return pd.DataFrame({
        "merchant_id": [f"M{str(i).zfill(3)}" for i in range(1, n + 1)],
        "name": [f"Merchant {i}" for i in range(1, n + 1)],
        "country": np.random.choice(["UK", "US", "DE"], n),
        "monthly_volume": np.random.uniform(10000, 300000, n),
        "dispute_rate": np.random.uniform(0, 0.005, n),
        "predicted_risk_proba": np.random.uniform(0, 1, n),
        "risk_band": pd.Categorical(
            np.random.choice(["low", "medium", "high"], n),
            categories=["low", "medium", "high"],
        ),
    })


class TestPortfolio:

    def test_output_keys(self, tmp_path):
        df = _make_predictions_df()
        result = aggregate_portfolio(df, tmp_path)
        expected_keys = [
            "total_merchants", "risk_band_counts", "risk_band_volume",
            "expected_high_risk_merchants", "total_monthly_volume",
            "total_expected_monthly_loss", "expected_loss_rate",
            "assumed_loss_rate", "top_10_risky_merchants",
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_merchant_count(self, tmp_path):
        df = _make_predictions_df(20)
        result = aggregate_portfolio(df, tmp_path)
        assert result["total_merchants"] == 20

    def test_expected_loss_positive(self, tmp_path):
        df = _make_predictions_df()
        result = aggregate_portfolio(df, tmp_path)
        assert result["total_expected_monthly_loss"] >= 0

    def test_top_10_capped(self, tmp_path):
        df = _make_predictions_df(50)
        result = aggregate_portfolio(df, tmp_path)
        assert len(result["top_10_risky_merchants"]) <= 10

    def test_json_saved(self, tmp_path):
        df = _make_predictions_df()
        aggregate_portfolio(df, tmp_path)
        assert (tmp_path / "portfolio_summary.json").exists()

    def test_zero_volume_no_division_error(self, tmp_path):
        df = _make_predictions_df(5)
        df["monthly_volume"] = 0.0
        result = aggregate_portfolio(df, tmp_path)
        assert result["expected_loss_rate"] == 0

    def test_loss_rate_formula(self, tmp_path):
        """Spot-check that expected loss = sum(proba * volume * loss_rate)."""
        df = pd.DataFrame({
            "merchant_id": ["M001"], "name": ["Test"], "country": ["UK"],
            "monthly_volume": [100000.0], "dispute_rate": [0.001],
            "predicted_risk_proba": [0.5],
            "risk_band": pd.Categorical(["medium"], categories=["low", "medium", "high"]),
        })
        result = aggregate_portfolio(df, tmp_path, assumed_loss_rate=0.10)
        # 0.5 * 100000 * 0.10 = 5000
        assert result["total_expected_monthly_loss"] == 5000.0
