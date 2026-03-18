# async pdf ingestion
# tries pdfplumber first, falls back to raw stream parsing for minimal pdfs
# uses asyncio.to_thread to keep the loop unblocked
# in prod youd use celery or sqs, this just shows the intent

import asyncio
import logging
import re
from pathlib import Path
from typing import Optional

from ingestion.schemas import PDFExtraction

logger = logging.getLogger(__name__)


def _extract_with_pdfplumber(path: Path) -> str:
    import pdfplumber
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                texts.append(text)
    return "\n".join(texts)


def _extract_from_raw_stream(path: Path) -> str:
    """fallback — pull text from raw pdf stream via regex"""
    raw = path.read_bytes()
    m = re.search(b"stream\n(.+?)\nendstream", raw, re.DOTALL)
    if not m:
        return ""
    stream = m.group(1).decode("latin-1", errors="replace")
    parts = re.findall(r"\(([^)]*)\)\s*Tj", stream)
    lines = []
    for p in parts:
        p = p.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
        lines.append(p)
    return "\n".join(lines)


def _extract_text_sync(path: Path) -> str:
    """try pdfplumber then raw stream, pick whichever looks better"""
    pdfplumber_text = _extract_with_pdfplumber(path)
    raw_text = _extract_from_raw_stream(path)

    keywords = ["merchant", "country", "registration", "volume", "risk", "bnpl"]
    pdfplumber_score = sum(1 for w in keywords if w in pdfplumber_text.lower())
    raw_score = sum(1 for w in keywords if w in raw_text.lower())

    if pdfplumber_score >= raw_score and pdfplumber_score > 0:
        logger.info("Using pdfplumber extraction (score=%d)", pdfplumber_score)
        return pdfplumber_text
    elif raw_score > 0:
        logger.info("Using raw stream extraction (score=%d vs pdfplumber=%d)", raw_score, pdfplumber_score)
        return raw_text
    else:
        return pdfplumber_text if len(pdfplumber_text) >= len(raw_text) else raw_text


def _parse_structured_fields(raw: str) -> dict:
    """best effort regex extraction of structured fields"""
    fields: dict[str, Optional[str]] = {}

    m = re.search(r"Merchant:\s*(.+?)(?:\.|$)", raw)
    fields["merchant_name"] = m.group(1).strip() if m else None

    m = re.search(r"Country:\s*(.+?)(?:\.|$)", raw)
    fields["country"] = m.group(1).strip() if m else None

    m = re.search(r"Registration:\s*(\S+)", raw)
    fields["registration_number"] = m.group(1).rstrip(".") if m else None

    m = re.search(r"Monthly volume band:\s*(.+?)(?:\.|$)", raw)
    fields["volume_band"] = m.group(1).strip() if m else None

    m = re.search(r"Internal flag:\s*(\w+)", raw)
    fields["internal_flag"] = m.group(1).strip() if m else None

    m = re.search(r"Section 2.*?\n(.+?)(?:Section 3|$)", raw, re.DOTALL)
    fields["key_terms"] = m.group(1).strip() if m else None

    return fields


async def ingest_pdf_async(path: Path) -> PDFExtraction:
    """extract text + structured fields, runs blocking io in a thread"""
    logger.info("Starting async PDF ingestion for %s", path.name)

    raw_text = await asyncio.to_thread(_extract_text_sync, path)
    logger.info("Extracted %d chars from PDF", len(raw_text))

    fields = _parse_structured_fields(raw_text)

    extraction = PDFExtraction(source_file=str(path.name), raw_text=raw_text, **fields)
    logger.info("PDF extraction: merchant=%s, reg=%s", extraction.merchant_name, extraction.registration_number)
    return extraction


def ingest_pdf_sync(path: Path) -> PDFExtraction:
    """sync wrapper for tests"""
    return asyncio.run(ingest_pdf_async(path))
