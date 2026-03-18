# AI Usage

## Models

| Model | Provider | Used for |
|-------|----------|----------|
| Claude sonnet | Anthropic | report generation (when api key is set) |
| GPT-4 (optional) | OpenAI | alternative llm provider |
| Mock fallback | n/a | template report, no key needed |

## How I used AI during development

**Architecture stuff:** Bounced ideas off Claude for how to wire 5 data sources into one collated view. Also discussed whether LR or tree-based models make more sense for a 50-merchant underwriting dataset — went with LR for interpretability, DT as a sanity check.

**Scaffolding:** Used Claude to get the FastAPI mock server, pydantic schemas, and basic ingestion structure started. Reviewed and rewrote most of it to fit the actual data.

**Example prompt I used for schemas:**
> "Create Pydantic v2 schemas for validating merchant CSV rows: merchant_id (M001 format), name, country, registration_number (optional), monthly_volume (non-negative), dispute_count (non-negative), transaction_count (positive)."

**Debugging:** PDF regex extraction was annoying — the provided pdf has overlapping character positions so pdfplumber gives garbled output. Used Claude to work through the raw stream parsing fallback. Also hit some pandas merge gotchas and sklearn stratified split issues with the tiny dataset.

**Report prompts:** Went through a few iterations on the system + user prompts in `reporting/llm_report.py`. The system prompt tells the LLM to act as a risk analyst, the user prompt feeds it all the pipeline data and asks for a 6-section report.

## The prompts

### System prompt
```
You are a senior risk analyst at a BNPL (Buy Now Pay Later) company.
You produce concise, data-driven underwriting reports for the risk committee.
Your reports are clear, professional, and highlight actionable findings.
Remember: risk is acceptable if it is priced—i.e., understood and quantified.
```

### Report prompt
Full template is in `reporting/llm_report.py` — its the `REPORT_PROMPT_TEMPLATE` variable. Basically dumps all the pipeline outputs (portfolio json, model metrics, top risk merchants, pdf context, scraped data) and asks for executive summary, portfolio overview, model findings, red flags, recommendations, appendix.

## Ethics stuff

- **Scraping:** set a clear user-agent, 1s delay between requests, static fallback if site changes. no auth bypass
- **Data:** everything processed locally. llm api (when used) only gets aggregated stats not raw PII
- **Model:** LR chosen partly for explainability — coefficients get logged and show up in the report
