# Assumptions & Trade-offs

## Data assumptions

1. **Dispute rate as risk proxy** — `dispute_count / transaction_count` is the best signal we have. In prod youd use time-windowed rates with lagged features

2. **0.002 threshold** — roughly top quartile. needs calibrating from actual loss data + business risk appetite

3. **5% loss rate** — placeholder for expected loss calc. real number comes from chargeback history

4. **PDF maps to M001** — the sample pdf has registration `09446239` which matches M001 in the csv

5. **Deterministic mock API** — seeded from merchant_id hash so rerunning gives identical output

## Architecture decisions

| Choice | Why | Downside |
|--------|-----|----------|
| Logistic Regression | interpretable, underwriting needs explainable decisions | less expressive than ensembles |
| Decision Tree (secondary) | captures non-linear stuff, useful for comparison | overfits on small data |
| Sync API calls | simpler, 50 merchants is fine | would need async + pooling at scale |
| `asyncio.to_thread` for PDF | shows async intent | prod = celery/sqs |
| In-memory country cache | avoids duplicate REST Countries calls | prod = redis |
| Static scrape fallback | pipeline always completes | fallback data goes stale |
| dispute_rate excluded from features | prevents data leakage (target derived from it) | fewer features |

## What id do next (production)

1. **Monitoring** — prometheus metrics for ingestion latency, validation failure rates, model drift (PSI on features)
2. **Retraining** — monthly with fresh dispute data. model versioning via mlflow
3. **Idempotency** — tag each run with a run_id, store outputs in `output/{run_id}/`
4. **Data governance** — lineage tracking, PII tagging, audit logs
5. **More tests** — integration test (full pipeline), property-based tests (hypothesis), model regression tests
6. **Scale** — polars or spark if merchant count grows. celery for pdf processing
7. **Rate limiting** — exponential backoff + jitter for external apis. circuit breakers
8. **LLM guardrails** — validate llm output, check for hallucinated merchant names, verify stats match pipeline data
