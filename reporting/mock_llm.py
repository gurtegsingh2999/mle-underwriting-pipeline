# mock llm report — template based, no api keys needed
# produces the same structure wed ask claude/gpt for

import json
import logging
from datetime import date
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _fmt_currency(amount: float) -> str:
    return f"${amount:,.0f}"


def _fmt_pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"


def _executive_summary(portfolio: dict, n_countries: int) -> str:
    total = portfolio.get("total_merchants", 0)
    volume = portfolio.get("total_monthly_volume", 0)
    loss = portfolio.get("total_expected_monthly_loss", 0)
    loss_rate = portfolio.get("expected_loss_rate", 0)
    exp_high = portfolio.get("expected_high_risk_merchants", 0)
    bands = portfolio.get("risk_band_counts", {})

    return f"""## 1. Executive Summary

This portfolio comprises **{total} merchants** processing {_fmt_currency(volume)} \
in monthly volume across **{n_countries} countries**.

Based on logistic regression, **{bands.get('high', 0)} merchant(s)** are classified \
high-risk and **{bands.get('medium', 0)}** medium-risk. Estimated monthly expected \
loss is {_fmt_currency(loss)} (loss rate: {_fmt_pct(loss_rate)}), with **{exp_high:.1f}** \
merchants showing elevated risk on a probability-weighted basis.

The portfolio is predominantly low-risk, but a small cluster warrants review \
before the next settlement cycle."""


def _portfolio_overview(portfolio: dict, df: pd.DataFrame) -> str:
    bands = portfolio.get("risk_band_counts", {})
    vol = portfolio.get("risk_band_volume", {})

    if "country" in df.columns:
        top = df["country"].value_counts().head(5)
        geo = "\n".join(f"  - {c}: {n} merchants" for c, n in top.items())
    else:
        geo = "  - Country data unavailable"

    return f"""## 2. Portfolio Overview

| Metric | Value |
|--------|-------|
| Total merchants | {portfolio.get('total_merchants', 0)} |
| Total monthly volume | {_fmt_currency(portfolio.get('total_monthly_volume', 0))} |
| Low-risk | {bands.get('low', 0)} ({_fmt_currency(vol.get('low', 0))} vol) |
| Medium-risk | {bands.get('medium', 0)} ({_fmt_currency(vol.get('medium', 0))} vol) |
| High-risk | {bands.get('high', 0)} ({_fmt_currency(vol.get('high', 0))} vol) |
| Expected monthly loss | {_fmt_currency(portfolio.get('total_expected_monthly_loss', 0))} |
| Assumed loss rate | {_fmt_pct(portfolio.get('assumed_loss_rate', 0.05), 0)} of volume |

**Top 5 geographies:**
{geo}"""


def _model_findings(metrics: dict) -> str:
    lr = metrics.get("logistic_regression", {})
    dt = metrics.get("decision_tree", {})
    ds = metrics.get("dataset", {})

    coefs = lr.get("coefficients", {})
    sorted_coefs = sorted(coefs.items(), key=lambda x: abs(x[1]), reverse=True)
    coef_lines = "\n".join(
        f"  - **{name}**: {val:+.4f} ({'↑' if val > 0 else '↓'} risk)"
        for name, val in sorted_coefs
    )

    dt_imp = dt.get("feature_importances", {})
    dt_lines = "\n".join(
        f"  - {n}: {v:.4f}" for n, v in sorted(dt_imp.items(), key=lambda x: x[1], reverse=True)[:5]
    )

    return f"""## 3. Risk Model Findings

**Primary model:** Logistic Regression (interpretability matters in underwriting).

- AUC: **{lr.get('auc', 'N/A')}**
- Train/test: {ds.get('train_size', '?')}/{ds.get('test_size', '?')} merchants
- Target distribution: {ds.get('target_distribution', {})}

**LR coefficients (risk drivers):**
{coef_lines}

**Decision Tree importances:**
{dt_lines}

Positive LR coefficient = associated with higher dispute risk."""


def _red_flags(portfolio: dict) -> str:
    top = portfolio.get("top_10_risky_merchants", [])
    if not top:
        return "## 4. Red Flags & Watch List\n\nNo merchants above risk threshold."

    rows = []
    for m in top[:10]:
        rows.append(
            f"| {m.get('name', '?')} | {m.get('merchant_id', '')} | "
            f"{m.get('country', '')} | {_fmt_currency(m.get('monthly_volume', 0))} | "
            f"{m.get('dispute_rate', 0):.4f} | {m.get('predicted_risk_proba', 0):.2f} | "
            f"{m.get('risk_band', '?')} |"
        )

    highest = top[0]
    return f"""## 4. Red Flags & Watch List

| Merchant | ID | Country | Volume | Dispute Rate | Risk Prob | Band |
|----------|-----|---------|--------|--------------|-----------|------|
{chr(10).join(rows)}

**Priority:** {highest.get('name', '?')} ({highest.get('merchant_id', '')}) — \
risk prob {highest.get('predicted_risk_proba', 0):.2f}, dispute rate \
{highest.get('dispute_rate', 0):.4f}. Recommend enhanced monitoring or volume cap."""


def _recommendations(portfolio: dict) -> str:
    lr = portfolio.get("assumed_loss_rate", 0.05)
    return f"""## 5. Recommendations

1. **Immediate:** Review high-risk merchants before next settlement. Focus on dispute rates > 0.002.
2. **Volume controls:** Cap or require collateral for merchants with risk probability > 0.5.
3. **Registration:** Validate Companies House registration for UK merchants; flag those without for KYC.
4. **Calibrate:** Assumed loss rate is {_fmt_pct(lr, 0)} — calibrate against real chargeback data.
5. **Monitoring:** Alert on merchants whose dispute rate jumps >50% month-over-month.
6. **Enrich:** Add Companies House data (status, incorporation date) to improve model for UK merchants."""


def _appendix(metrics: dict, portfolio: dict, pdf_text: str, scraped: Optional[dict]) -> str:
    ds = metrics.get("dataset", {})

    if scraped:
        scrape_info = (f"Value props: {len(scraped.get('value_propositions', []))}, "
                       f"Partners: {len(scraped.get('partners', []))}, "
                       f"Stats: {scraped.get('stats', {})}")
    else:
        scrape_info = "Unavailable"

    snippet = (pdf_text[:300] + "...") if len(pdf_text) > 300 else (pdf_text or "None")

    return f"""## 6. Appendix

**Data sources:** CSV ({ds.get('total_merchants', '?')} merchants), Mock API, \
REST Countries, PDF (async), claritypay.com scrape ({scrape_info}).

**Model:** LR + DT, train/test {ds.get('train_size', '?')}/{ds.get('test_size', '?')}, \
target = high_dispute_risk (dispute_rate > 0.002).

**Assumptions:**
- Dispute rate is a reasonable proxy for future risk
- 0.002 threshold ≈ top quartile (calibrate from real data)
- {_fmt_pct(portfolio.get('assumed_loss_rate', 0.05), 0)} loss rate is a placeholder
- No time-decay applied to data

**PDF context:**
```
{snippet}
```

**Limitations:** Small dataset (50 merchants), no time-series features, \
loss rate not calibrated, model may not generalise to new geographies."""


def generate_mock_report(
    predictions_df: pd.DataFrame,
    portfolio: dict,
    metrics: dict,
    pdf_text: str = "",
    scraped_data: Optional[dict] = None,
) -> str:
    """stitch sections into the final report"""
    logger.info("Generating mock report (no LLM API)")

    n_countries = predictions_df["country"].nunique() if "country" in predictions_df.columns else 0

    header = f"""# Merchant Underwriting Report
**Generated:** {date.today().isoformat()}
**Pipeline:** MLE Take-Home — Merchant Risk Assessment
**Report type:** Automated (template-based, no LLM API key configured)

---"""

    sections = [
        _executive_summary(portfolio, n_countries),
        _portfolio_overview(portfolio, predictions_df),
        _model_findings(metrics),
        _red_flags(portfolio),
        _recommendations(portfolio),
        _appendix(metrics, portfolio, pdf_text, scraped_data),
    ]

    report = header + "\n\n" + "\n\n".join(sections)
    logger.info("Mock report: %d chars, %d sections", len(report), len(sections))
    return report
