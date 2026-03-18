# MLE Take-Home: Merchant Underwriting Pipeline

See [README_ASSIGNMENT.md](README_ASSIGNMENT.md) for the full brief.

## Quick start

```bash
pip install -r requirements.txt

# run full pipeline (mock report, no api key needed)
python main.py

# with a real llm
LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-... python main.py

# tests
python -m pytest tests/ -v
```

## What it does

7 step pipeline: ingest 5 sources -> collate -> features -> model -> portfolio -> report

1. **Mock API** — FastAPI on localhost:8199, auto-managed, deterministic
2. **Ingest** — CSV (validated), mock API, REST Countries, PDF (async), claritypay.com scrape
3. **Collate** — one row per merchant from all sources
4. **Features** — volume_band, risk flags, region encoding etc
5. **Model** — Logistic Regression + Decision Tree for comparison
6. **Portfolio** — expected high-risk count, expected loss
7. **Report** — LLM or mock template fallback

## Outputs (`output/`)

- `collated_merchants.csv` — merged dataset
- `features.csv` — engineered features + target
- `predictions.csv` — predictions + risk bands
- `model_metrics.json` — AUC, classification reports, coefficients
- `portfolio_summary.json` — portfolio level risk aggregation
- `underwriting_report.md` — the report

## Project structure

```
config.py              # paths, urls, thresholds
main.py                # pipeline orchestrator
mock_api/server.py     # fastapi mock risk api
ingestion/
  schemas.py           # pydantic schemas
  csv_ingest.py        # csv loader + validator
  api_client.py        # mock api client
  rest_countries.py    # country enrichment
  pdf_ingest.py        # async pdf extraction
  scraper.py           # claritypay.com + fallback
collation/collate.py   # merge all sources
features/features.py   # feature engineering
model/
  train.py             # risk model training
  portfolio.py         # portfolio aggregation
reporting/
  llm_report.py        # llm report (anthropic/openai/mock)
  mock_llm.py          # template based mock report
tests/                 # unit tests
docs/
  AI_USAGE.md
  ASSUMPTIONS.md
```

## Env vars

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_PROVIDER` | `mock` | `anthropic`, `openai`, or `mock` |
| `ANTHROPIC_API_KEY` | — | needed if provider=anthropic |
| `OPENAI_API_KEY` | — | needed if provider=openai |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | model name |
| `LOG_LEVEL` | `INFO` | python log level |

## Key decisions

- **LR over complex models** — interpretability is non-negotiable in underwriting
- **dispute_rate excluded from features** — its the basis of the target (data leakage)
- **Pydantic v2** for schema validation on everything
- **Async PDF** via `asyncio.to_thread` (prod: celery/sqs)
- **Deterministic mock API** seeded by merchant_id for idempotency
- **Fallbacks everywhere** — scraper, llm, pdf extraction

More detail in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) and [docs/AI_USAGE.md](docs/AI_USAGE.md).
