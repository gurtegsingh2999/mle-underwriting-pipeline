# feature engineering + model training tests

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from features.features import build_features, assign_volume_band, FEATURE_COLS
from model.train import train_risk_model


def _make_sample_df(n=20):
    np.random.seed(42)
    return pd.DataFrame({
        "merchant_id": [f"M{str(i).zfill(3)}" for i in range(1, n + 1)],
        "name": [f"Merchant {i}" for i in range(1, n + 1)],
        "country": np.random.choice(["UK", "US", "DE", "FR"], n),
        "registration_number": [f"REG{i}" if i % 2 == 0 else None for i in range(1, n + 1)],
        "monthly_volume": np.random.uniform(10000, 300000, n),
        "dispute_count": np.random.randint(0, 8, n),
        "transaction_count": np.random.randint(500, 6000, n),
        "api_risk_flag": np.random.choice(["low", "medium", "high"], n),
        "api_avg_ticket_size": np.random.uniform(10, 60, n),
        "region": np.random.choice(["Europe", "Americas"], n),
    })


class TestFeatures:

    def test_volume_bands(self):
        assert assign_volume_band(5000) == "micro"
        assert assign_volume_band(50000) == "small"
        assert assign_volume_band(100000) == "medium"
        assert assign_volume_band(200000) == "large"

    def test_all_columns_present(self):
        feat = build_features(_make_sample_df())
        for col in FEATURE_COLS + ["high_dispute_risk", "volume_band"]:
            assert col in feat.columns, f"Missing: {col}"

    def test_dispute_rate(self):
        df = _make_sample_df()
        feat = build_features(df)
        expected = df["dispute_count"] / df["transaction_count"]
        pd.testing.assert_series_equal(feat["dispute_rate"], expected, check_names=False)

    def test_target_binary(self):
        feat = build_features(_make_sample_df())
        assert set(feat["high_dispute_risk"].unique()).issubset({0, 1})

    def test_no_nans_in_features(self):
        feat = build_features(_make_sample_df())
        for col in FEATURE_COLS:
            assert feat[col].isna().sum() == 0, f"NaN in {col}"


class TestModelTraining:

    def _build_feat_df(self, n=30):
        np.random.seed(42)
        df = pd.DataFrame({
            "merchant_id": [f"M{str(i).zfill(3)}" for i in range(1, n + 1)],
            "name": [f"Merchant {i}" for i in range(1, n + 1)],
            "country": np.random.choice(["UK", "US", "DE"], n),
            "registration_number": [None] * n,
            "monthly_volume": np.random.uniform(10000, 300000, n),
            "dispute_count": np.random.randint(0, 10, n),
            "transaction_count": np.random.randint(500, 6000, n),
            "api_risk_flag": np.random.choice(["low", "medium", "high"], n),
            "api_avg_ticket_size": np.random.uniform(10, 60, n),
            "region": np.random.choice(["Europe", "Americas"], n),
        })
        return build_features(df)

    def test_output_structure(self, tmp_path):
        result = train_risk_model(self._build_feat_df(), tmp_path)
        assert "model_lr" in result
        assert "model_dt" in result
        assert "predictions_df" in result
        assert "metrics" in result
        assert "predicted_risk_proba" in result["predictions_df"].columns
        assert "risk_band" in result["predictions_df"].columns

    def test_metrics_saved(self, tmp_path):
        train_risk_model(self._build_feat_df(), tmp_path)
        assert (tmp_path / "model_metrics.json").exists()
