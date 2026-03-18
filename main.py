#!/usr/bin/env python3
# runs the whole pipeline end to end
# mock api -> ingest -> collate -> features -> model -> portfolio -> report
#
# usage:
#   python main.py
#   LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-... python main.py

import asyncio
import logging
import multiprocessing
import time

import config
from ingestion.csv_ingest import load_merchants_csv
from ingestion.api_client import fetch_all_merchants_risk
from ingestion.rest_countries import enrich_countries
from ingestion.pdf_ingest import ingest_pdf_async
from ingestion.scraper import scrape_claritypay
from collation.collate import collate
from features.features import build_features
from model.train import train_risk_model
from model.portfolio import aggregate_portfolio
from reporting.llm_report import generate_report

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def _run_mock_api():
    import uvicorn
    from mock_api.server import app
    uvicorn.run(app, host=config.MOCK_API_HOST, port=config.MOCK_API_PORT,
                log_level="warning")


def start_mock_api() -> multiprocessing.Process:
    """spin up the mock api as a daemon, wait til its healthy"""
    proc = multiprocessing.Process(target=_run_mock_api, daemon=True)
    proc.start()
    logger.info("mock api starting on %s (pid=%d)", config.MOCK_API_BASE_URL, proc.pid)

    import httpx
    for attempt in range(30):
        try:
            r = httpx.get(f"{config.MOCK_API_BASE_URL}/health", timeout=1.0)
            if r.status_code == 200:
                logger.info("mock api ready")
                return proc
        except httpx.RequestError:
            if attempt > 0 and attempt % 10 == 0:
                logger.debug("still waiting for mock api (attempt %d)...", attempt)
        time.sleep(0.3)
    raise RuntimeError("mock api didn't come up within 9s")


async def run_pipeline():
    output_dir = config.OUTPUT_DIR

    # mock api
    logger.info("starting mock api")
    api_proc = start_mock_api()

    try:
        # ingest
        logger.info("ingesting csv")
        merchants_df, csv_errors = load_merchants_csv(config.MERCHANTS_CSV)
        if csv_errors:
            logger.warning("csv rejected %d rows", len(csv_errors))

        merchant_ids = merchants_df["merchant_id"].tolist()

        logger.info("ingesting from mock api")
        api_records, api_failed = fetch_all_merchants_risk(
            config.MOCK_API_BASE_URL, merchant_ids
        )

        logger.info("enriching countries")
        country_names = merchants_df["country"].unique().tolist()
        country_enrichments = enrich_countries(config.REST_COUNTRIES_BASE, country_names)

        # runs in a thread via asyncio.to_thread
        # in prod youd use celery or sqs or something
        logger.info("extracting pdf (async)")
        pdf_extraction = await ingest_pdf_async(config.SAMPLE_PDF)

        logger.info("scraping claritypay.com")
        scraped_data = scrape_claritypay(
            config.CLARITYPAY_URL,
            user_agent=config.SCRAPE_USER_AGENT,
            delay=config.SCRAPE_DELAY_SECONDS,
        )

        # collate into one df
        logger.info("collating sources")
        collated_df = collate(
            merchants_df, api_records, country_enrichments,
            pdf_extraction, scraped_data,
        )
        collated_df.to_csv(output_dir / "collated_merchants.csv", index=False)

        # features
        logger.info("building features")
        feat_df = build_features(collated_df, config.HIGH_DISPUTE_RATE_THRESHOLD)
        feat_df.to_csv(output_dir / "features.csv", index=False)

        # model
        logger.info("training risk model")
        model_result = train_risk_model(
            feat_df, output_dir,
            test_size=config.TEST_SIZE,
            random_seed=config.RANDOM_SEED,
        )
        predictions_df = model_result["predictions_df"]
        predictions_df.to_csv(output_dir / "predictions.csv", index=False)

        # portfolio
        logger.info("aggregating portfolio")
        portfolio = aggregate_portfolio(
            predictions_df, output_dir,
            assumed_loss_rate=config.ASSUMED_LOSS_RATE,
        )

        # report (llm if key available, mock otherwise)
        logger.info("generating report")
        pdf_text = collated_df.attrs.get("pdf_raw_text", "")
        scraped_meta = {
            "value_propositions": collated_df.attrs.get("scraped_value_props", []),
            "partners": collated_df.attrs.get("scraped_partners", []),
            "stats": collated_df.attrs.get("scraped_stats", {}),
        }

        report = generate_report(
            predictions_df=predictions_df,
            portfolio=portfolio,
            metrics=model_result["metrics"],
            output_dir=output_dir,
            pdf_text=pdf_text,
            scraped_data=scraped_meta,
            provider=config.LLM_PROVIDER,
            api_key=(config.ANTHROPIC_API_KEY if config.LLM_PROVIDER == "anthropic"
                     else config.OPENAI_API_KEY),
            model=config.LLM_MODEL,
        )

        logger.info("done — outputs in %s", output_dir)

        return {
            "collated_df": collated_df,
            "predictions_df": predictions_df,
            "portfolio": portfolio,
            "metrics": model_result["metrics"],
            "report": report,
        }
    finally:
        if api_proc.is_alive():
            api_proc.terminate()
            api_proc.join(timeout=5)
            logger.info("mock api stopped")


def main():
    result = asyncio.run(run_pipeline())
    print("\ndone. outputs in:", config.OUTPUT_DIR)
    for f in ["collated_merchants.csv", "features.csv", "predictions.csv",
              "model_metrics.json", "portfolio_summary.json", "underwriting_report.md"]:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
