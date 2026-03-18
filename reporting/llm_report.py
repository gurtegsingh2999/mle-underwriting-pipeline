# llm report generation
# supports anthropic, openai, or a mock fallback

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# prompts — documented here for ai_usage.md

SYSTEM_PROMPT = """You are a senior risk analyst at a BNPL (Buy Now Pay Later) company.
You produce concise, data-driven underwriting reports for the risk committee.
Your reports are clear, professional, and highlight actionable findings.
Remember: risk is acceptable if it is priced—i.e., understood and quantified."""

REPORT_PROMPT_TEMPLATE = """Generate a concise underwriting report (1–2 pages) for the risk team based on the following pipeline outputs.

## Portfolio Summary
{portfolio_json}

## Merchant Data (top-level stats)
- Total merchants: {n_merchants}
- Countries represented: {n_countries}
- Total monthly volume: ${total_volume:,.0f}
- Overall dispute rate: {overall_dispute_rate:.4f}

## Risk Model Results
- Model: Logistic Regression (primary), Decision Tree (secondary)
- AUC: {auc}
- Risk band distribution: {risk_bands}
- Key risk drivers (LR coefficients): {coefficients}

## Top 10 Highest-Risk Merchants
{top_risk_json}

## PDF Context (Merchant Terms Summary)
{pdf_context}

## Market Context (from claritypay.com)
{scraped_context}

---

structure it as:
1. **Executive Summary** — 2–3 sentence overview.
2. **Portfolio Overview** — Key stats, volume, geography.
3. **Risk Model Findings** — Performance, features, risk bands.
4. **Red Flags & Watch List** — Merchants needing attention.
5. **Recommendations** — Concrete next steps.
6. **Appendix** — Assumptions and limitations.

Be specific with numbers. Name individual merchants when flagging risks."""


def _build_prompt(predictions_df, portfolio, metrics, pdf_text, scraped_data):
    """put together the prompt from pipeline outputs"""
    return REPORT_PROMPT_TEMPLATE.format(
        portfolio_json=json.dumps(portfolio, indent=2, default=str),
        n_merchants=portfolio.get("total_merchants", len(predictions_df)),
        n_countries=predictions_df["country"].nunique() if "country" in predictions_df.columns else "N/A",
        total_volume=portfolio.get("total_monthly_volume", 0),
        overall_dispute_rate=predictions_df["dispute_rate"].mean() if "dispute_rate" in predictions_df.columns else 0,
        auc=metrics.get("logistic_regression", {}).get("auc", "N/A"),
        risk_bands=json.dumps(portfolio.get("risk_band_counts", {}), default=str),
        coefficients=json.dumps(metrics.get("logistic_regression", {}).get("coefficients", {}), indent=2, default=str),
        top_risk_json=json.dumps(portfolio.get("top_10_risky_merchants", []), indent=2, default=str),
        pdf_context=pdf_text[:2000] if pdf_text else "Not available",
        scraped_context=json.dumps(scraped_data, indent=2, default=str) if scraped_data else "Not available",
    )


def _call_anthropic(system, prompt, api_key, model):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    try:
        response = client.messages.create(
            model=model, max_tokens=4096, system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        if not response.content:
            raise ValueError("Anthropic returned empty content")
        return response.content[0].text
    except Exception as e:
        logger.error("Anthropic API call failed: %s", e)
        raise


def _call_openai(system, prompt, api_key, model):
    import openai
    client = openai.OpenAI(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=model, max_tokens=4096,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        if not response.choices:
            raise ValueError("OpenAI returned empty choices")
        return response.choices[0].message.content
    except Exception as e:
        logger.error("OpenAI API call failed: %s", e)
        raise


def _generate_mock_report(predictions_df, portfolio, metrics, pdf_text="", scraped_data=None):
    """template fallback — delegates to mock_llm"""
    from reporting.mock_llm import generate_mock_report
    return generate_mock_report(
        predictions_df=predictions_df,
        portfolio=portfolio,
        metrics=metrics,
        pdf_text=pdf_text,
        scraped_data=scraped_data,
    )


def generate_report(
    predictions_df: pd.DataFrame,
    portfolio: dict,
    metrics: dict,
    output_dir: Path,
    pdf_text: str = "",
    scraped_data: Optional[dict] = None,
    provider: str = "mock",
    api_key: str = "",
    model: str = "claude-sonnet-4-20250514",
) -> str:
    """generate the report — provider is anthropic, openai, or mock"""
    logger.info("generating report (provider=%s)", provider)

    if provider == "mock" or not api_key:
        if provider != "mock":
            logger.info("no api key available for %s, falling back to mock report", provider)
        report_text = _generate_mock_report(
            predictions_df, portfolio, metrics,
            pdf_text=pdf_text, scraped_data=scraped_data,
        )
    else:
        prompt = _build_prompt(predictions_df, portfolio, metrics, pdf_text, scraped_data or {})

        # save prompt for ai usage docs
        with open(output_dir / "llm_prompt.txt", "w") as f:
            f.write(f"SYSTEM:\n{SYSTEM_PROMPT}\n\n---\n\nUSER:\n{prompt}")
        logger.info("saved llm prompt to llm_prompt.txt")

        try:
            if provider == "anthropic":
                report_text = _call_anthropic(SYSTEM_PROMPT, prompt, api_key, model)
            elif provider == "openai":
                report_text = _call_openai(SYSTEM_PROMPT, prompt, api_key, model)
            else:
                raise ValueError(f"Unknown provider: {provider}")
        except Exception as e:
            logger.warning("llm call failed (%s), using mock instead: %s", provider, e)
            report_text = _generate_mock_report(
                predictions_df, portfolio, metrics,
                pdf_text=pdf_text, scraped_data=scraped_data,
            )

    report_path = output_dir / "underwriting_report.md"
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info("report saved to %s (%d chars)", report_path, len(report_text))
    return report_text
