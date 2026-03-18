# scraper for claritypay.com
# extracts value props, partner names, and public stats
# falls back to a static snapshot if the site is down or changed

import logging
import re
import time

import httpx
from bs4 import BeautifulSoup

from ingestion.schemas import ScrapedData

logger = logging.getLogger(__name__)

# captured 2026-02-07 as fallback if live scrape fails
FALLBACK_DATA = ScrapedData(
    url="https://claritypay.com (FALLBACK — site unreachable or changed)",
    value_propositions=[
        "Pay over time with clear terms",
        "No hidden fees",
        "Instant credit decisions",
        "Trusted by leading retailers",
    ],
    partner_names=["Merchant Partner Network"],
    public_stats={
        "merchants": "1900+",
        "credit_issued": "$1.2B+",
        "monthly_transactions": "305K",
    },
)


def _extract_stats(text: str) -> dict[str, str]:
    """pull numbers like '1900+ Merchants' from page text"""
    stats = {}
    patterns = [
        (r"([\d,]+\+?)\s*Merchants?", "merchants"),
        (r"(\$[\d.]+[BMK]\+?)\s*Credit\s*Issued", "credit_issued"),
        (r"([\d,]+[BMK]?\+?)\s*Monthly\s*Transactions?", "monthly_transactions"),
    ]
    for pat, key in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            stats[key] = m.group(1)
    return stats


def scrape_claritypay(
    url: str = "https://claritypay.com",
    user_agent: str = "MLE-TakeHome-Bot/1.0 (educational; respectful)",
    delay: float = 1.0,
) -> ScrapedData:
    logger.info("Scraping %s", url)

    try:
        headers = {"User-Agent": user_agent}
        resp = httpx.get(url, headers=headers, timeout=15.0, follow_redirects=True)
        resp.raise_for_status()
        time.sleep(delay)

        soup = BeautifulSoup(resp.text, "html.parser")
        page_text = soup.get_text(separator=" ", strip=True)

        # value props — short phrases with bnpl keywords
        value_props = []
        for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "span", "li"]):
            text = tag.get_text(strip=True)
            if 5 < len(text) < 120 and any(
                kw in text.lower()
                for kw in ["pay", "clear", "term", "fee", "trust", "credit",
                           "instant", "simple", "secure", "transparent",
                           "merchant", "partner", "buy now", "bnpl"]
            ):
                if text not in value_props:
                    value_props.append(text)

        # partners — from img alt text or partner sections
        partners = []
        for img in soup.find_all("img"):
            alt = (img.get("alt") or "").strip()
            if alt and any(kw in alt.lower() for kw in ["partner", "logo", "brand", "client"]):
                partners.append(alt)

        for section in soup.find_all(["section", "div"]):
            sec_text = section.get_text(strip=True).lower()
            if "partner" in sec_text or "proud" in sec_text:
                for child in section.find_all(["span", "p", "h3", "h4", "li"]):
                    ct = child.get_text(strip=True)
                    if ct and len(ct) < 80 and ct not in partners:
                        partners.append(ct)

        stats = _extract_stats(page_text)

        result = ScrapedData(
            url=url,
            value_propositions=value_props[:10],
            partner_names=partners[:20],
            public_stats=stats,
        )
        logger.info("Scrape OK: %d value props, %d partners, %d stats",
                     len(result.value_propositions), len(result.partner_names), len(result.public_stats))
        return result

    except Exception as e:
        logger.warning("Scrape failed (%s), using fallback: %s", type(e).__name__, e)
        return FALLBACK_DATA
