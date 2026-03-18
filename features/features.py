# feature engineering for the risk model
# derives features from collated data + a binary target (high_dispute_risk)

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VOLUME_BANDS = [
    (0, 30_000, "micro"),
    (30_000, 80_000, "small"),
    (80_000, 150_000, "medium"),
    (150_000, float("inf"), "large"),
]


def assign_volume_band(volume: float) -> str:
    for lo, hi, label in VOLUME_BANDS:
        if lo <= volume < hi:
            return label
    return "unknown"


def build_features(df: pd.DataFrame, high_dispute_threshold: float = 0.002) -> pd.DataFrame:
    """build model features + target from collated merchant data"""
    logger.info("Building features for %d merchants", len(df))
    feat = df.copy()

    # core ratios
    feat["dispute_rate"] = feat["dispute_count"] / feat["transaction_count"]
    feat["log_monthly_volume"] = np.log1p(feat["monthly_volume"])

    # volume bands
    feat["volume_band"] = feat["monthly_volume"].apply(assign_volume_band)

    # api risk flag -> numeric
    risk_map = {"low": 0, "medium": 1, "high": 2}
    if "api_risk_flag" in feat.columns:
        feat["api_risk_flag_encoded"] = feat["api_risk_flag"].map(risk_map).fillna(1).astype(int)
    else:
        feat["api_risk_flag_encoded"] = 1

    # api ticket size
    if "api_avg_ticket_size" in feat.columns:
        feat["api_avg_ticket_size"] = feat["api_avg_ticket_size"].fillna(
            feat["api_avg_ticket_size"].median()
        )
    else:
        feat["api_avg_ticket_size"] = 0.0

    # has uk registration
    feat["has_registration"] = feat["registration_number"].notna().astype(int)

    # region encoding
    if "region" in feat.columns:
        region_map = {r: i for i, r in enumerate(feat["region"].dropna().unique())}
        feat["region_encoded"] = feat["region"].map(region_map).fillna(-1).astype(int)
    else:
        feat["region_encoded"] = 0

    # target
    feat["high_dispute_risk"] = (feat["dispute_rate"] > high_dispute_threshold).astype(int)

    logger.info("Features done. Target dist: %s", feat["high_dispute_risk"].value_counts().to_dict())
    return feat


# dispute_rate excluded — target is derived from it so including it would be data leakage
FEATURE_COLS = [
    "log_monthly_volume",
    "api_risk_flag_encoded",
    "api_avg_ticket_size",
    "has_registration",
    "region_encoded",
]
