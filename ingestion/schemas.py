# pydantic schemas for validating data across all ingestion sources

from typing import Optional
from pydantic import BaseModel, Field, field_validator


class MerchantRow(BaseModel):
    """one row from merchants.csv"""
    merchant_id: str = Field(..., pattern=r"^M\d{3}$")
    name: str = Field(..., min_length=1)
    country: str = Field(..., min_length=2)
    registration_number: Optional[str] = None
    monthly_volume: float = Field(..., ge=0)
    dispute_count: int = Field(..., ge=0)
    transaction_count: int = Field(..., ge=1)

    @field_validator("registration_number", mode="before")
    @classmethod
    def empty_str_to_none(cls, v):
        # csv has empty strings for missing reg numbers
        if v == "" or v is None:
            return None
        return str(v)


class TransactionSummarySchema(BaseModel):
    last_30d_volume: float = Field(..., ge=0)
    last_30d_txn_count: int = Field(..., ge=0)
    avg_ticket_size: float = Field(..., ge=0)


class MockAPIResponse(BaseModel):
    merchant_id: str = Field(..., pattern=r"^M\d{3}$")
    internal_risk_flag: str = Field(..., pattern=r"^(low|medium|high)$")
    transaction_summary: TransactionSummarySchema
    last_review_date: Optional[str] = None


class CountryEnrichment(BaseModel):
    country_name: str
    region: Optional[str] = None
    subregion: Optional[str] = None
    population: Optional[int] = None
    cca2: Optional[str] = None


class PDFExtraction(BaseModel):
    source_file: str
    raw_text: str
    merchant_name: Optional[str] = None
    country: Optional[str] = None
    registration_number: Optional[str] = None
    volume_band: Optional[str] = None
    internal_flag: Optional[str] = None
    key_terms: Optional[str] = None


class ScrapedData(BaseModel):
    url: str
    value_propositions: list[str] = []
    partner_names: list[str] = []
    public_stats: dict[str, str] = {}
    raw_sections: dict[str, str] = {}
