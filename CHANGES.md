# Change log

Format: `DateTime : Change Reason : Change`

---

2026-02-07 : Initial implementation : Added MLE take-home assignment: README_ASSIGNMENT.md (candidate brief), data/merchants.csv (50 rows), data/sample_merchant_summary.pdf, data/simulated_api_contract.json, data/simulated_api_example_response.json, data/README.md, scripts/generate_sample_pdf.py, EVALUATION_RUBRIC.md (internal), README.md (repo root).

2026-03-18 : Candidate submission : Full pipeline implementation — ingestion (CSV, mock API, REST Countries, async PDF, scraper), collation, feature engineering, LR + DT risk model, portfolio aggregation, LLM report generation (Anthropic/OpenAI/mock). Fixed data leakage (dispute_rate removed from model features). Added retry logic with exponential backoff on API clients. Run-id based output dirs for idempotency. 62 unit tests passing.
