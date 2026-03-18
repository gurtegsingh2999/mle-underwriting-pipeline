# mock internal merchant risk api
# satisfies the contract in data/simulated_api_contract.json
# data is deterministic — seeded off merchant_id hash so reruns give same results

import hashlib
from datetime import date, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class TransactionSummary(BaseModel):
    last_30d_volume: float
    last_30d_txn_count: int
    avg_ticket_size: float


class MerchantRiskResponse(BaseModel):
    merchant_id: str
    internal_risk_flag: str  # low / medium / high
    transaction_summary: TransactionSummary
    last_review_date: Optional[str] = None


RISK_TIERS = ["low", "medium", "high"]
KNOWN_IDS = {f"M{str(i).zfill(3)}" for i in range(1, 51)}


def _seed(merchant_id: str) -> int:
    return int(hashlib.md5(merchant_id.encode()).hexdigest(), 16)


def _generate(merchant_id: str) -> MerchantRiskResponse:
    s = _seed(merchant_id)
    volume = 10_000 + (s % 300_000)
    txn_count = max(100, int(volume / (20 + s % 40)))
    return MerchantRiskResponse(
        merchant_id=merchant_id,
        internal_risk_flag=RISK_TIERS[s % 3],
        transaction_summary=TransactionSummary(
            last_30d_volume=volume,
            last_30d_txn_count=txn_count,
            avg_ticket_size=round(volume / max(txn_count, 1), 2),
        ),
        last_review_date=(date(2025, 6, 1) - timedelta(days=s % 365)).isoformat(),
    )


app = FastAPI(title="Internal Merchant Risk API", version="1.0.0")


@app.get("/merchants/{merchant_id}", response_model=MerchantRiskResponse)
def get_merchant_risk(merchant_id: str):
    mid = merchant_id.upper()
    if mid not in KNOWN_IDS:
        raise HTTPException(status_code=404, detail=f"Merchant {mid} not found")
    return _generate(mid)


@app.get("/merchants", response_model=list[MerchantRiskResponse])
def list_all_merchants():
    return [_generate(mid) for mid in sorted(KNOWN_IDS)]


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8199)
