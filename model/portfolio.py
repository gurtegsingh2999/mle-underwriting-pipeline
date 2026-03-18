# portfolio-level risk aggregation
# rolls up merchant predictions into expected loss, risk band breakdown etc

import logging
import json
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def aggregate_portfolio(
    predictions_df: pd.DataFrame,
    output_dir: Path,
    assumed_loss_rate: float = 0.05,
) -> dict:
    """aggregate to portfolio level"""
    logger.info("Aggregating portfolio for %d merchants", len(predictions_df))
    df = predictions_df.copy()

    band_counts = df["risk_band"].value_counts().to_dict()
    band_volume = df.groupby("risk_band", observed=True)["monthly_volume"].sum().to_dict()
    band_dispute_rate = df.groupby("risk_band", observed=True)["dispute_rate"].mean().to_dict()

    # expected high risk = sum of probabilities
    expected_high_risk = df["predicted_risk_proba"].sum()

    # expected loss = sum(p_risk * volume * loss_rate)
    df["expected_loss"] = df["predicted_risk_proba"] * df["monthly_volume"] * assumed_loss_rate
    total_expected_loss = df["expected_loss"].sum()
    total_volume = df["monthly_volume"].sum()

    # top 10 riskiest
    top_risk = (
        df.nlargest(10, "predicted_risk_proba")[
            ["merchant_id", "name", "country", "monthly_volume",
             "dispute_rate", "predicted_risk_proba", "risk_band"]
        ].to_dict(orient="records")
    )

    portfolio = {
        "total_merchants": len(df),
        "risk_band_counts": {str(k): int(v) for k, v in band_counts.items()},
        "risk_band_volume": {str(k): float(v) for k, v in band_volume.items()},
        "risk_band_avg_dispute_rate": {str(k): round(float(v), 6) for k, v in band_dispute_rate.items()},
        "expected_high_risk_merchants": round(float(expected_high_risk), 2),
        "total_monthly_volume": float(total_volume),
        "total_expected_monthly_loss": round(float(total_expected_loss), 2),
        "expected_loss_rate": round(float(total_expected_loss / total_volume), 6) if total_volume else 0,
        "assumed_loss_rate": assumed_loss_rate,
        "top_10_risky_merchants": top_risk,
    }

    with open(output_dir / "portfolio_summary.json", "w") as f:
        json.dump(portfolio, f, indent=2, default=str)

    logger.info("Portfolio: %d merchants, expected high-risk=%.1f, loss=$%.0f/mo",
                portfolio["total_merchants"],
                portfolio["expected_high_risk_merchants"],
                portfolio["total_expected_monthly_loss"])
    return portfolio
