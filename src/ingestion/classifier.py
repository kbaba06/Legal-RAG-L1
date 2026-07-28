"""10-K filing classification gate — validates that a PDF is an annual report (Form 10-K).

Runs after parsing (so we have text) but before chunking/embedding (to avoid wasting
compute and polluting the index with irrelevant documents). Also extracts filing
identity metadata (company, ticker, fiscal year) so downstream chunking/graph steps
don't need a second LLM round-trip for it.
"""

import json
import re

from langchain_groq import ChatGroq
from pydantic import BaseModel

from src.config import settings
from src.ingestion.models import FilingMetadata

# 10-K cover pages are highly templated EDGAR boilerplate, so pull what we can
# with regex before asking the LLM to confirm/fill gaps — cheaper and more
# reliable than pure-LLM extraction for this kind of fixed-format text.
_TICKER_PATTERN = re.compile(
    r"trading\s+symbol\(?s?\)?\s*[:\-]?\s*\n?\s*([A-Z]{1,6})\b",
    re.IGNORECASE,
)
_CIK_PATTERN = re.compile(r"\bCIK\b[^\d]{0,20}(\d{7,10})", re.IGNORECASE)
_FISCAL_YEAR_END_PATTERN = re.compile(
    r"for\s+the\s+fiscal\s+year\s+ended\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})",
    re.IGNORECASE,
)


class FilingClassificationResult(BaseModel):
    """Result of 10-K classification, including best-effort filing identity."""

    is_10k: bool
    confidence: float  # 0.0 to 1.0
    reason: str
    company_name: str = ""
    ticker: str = ""
    cik: str = ""
    fiscal_year: int | None = None
    period_end: str = ""
    filed_date: str = ""


CLASSIFICATION_PROMPT = """You are a filing classifier for a 10-K annual report RAG system.
Given the first portion of a document, determine whether it is an SEC Form 10-K
annual report (not a 10-Q quarterly report, 8-K current report, DEF 14A proxy
statement, prospectus, or any other filing type).

A genuine 10-K will contain:
- "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE SECURITIES EXCHANGE ACT"
  (or similar cover language)
- "FORM 10-K" on the cover page
- Item 1 (Business), Item 1A (Risk Factors), Item 7 (MD&A), Item 8 (Financial Statements) structure

Some fields below were already extracted via regex from the cover page and are
provided as hints — keep them if they look correct, or correct/fill them if they
look wrong or missing.

Regex-extracted hints:
{regex_hints}

Respond with ONLY a JSON object:
{{
    "is_10k": true/false,
    "confidence": 0.0 to 1.0,
    "reason": "brief explanation",
    "company_name": "exact registrant name as on the cover page, or empty string",
    "ticker": "trading symbol, or empty string",
    "cik": "10-digit CIK if visibly printed in the text, else empty string",
    "fiscal_year": integer fiscal year this filing covers, or null,
    "period_end": "ISO date (YYYY-MM-DD) of fiscal year end, or empty string",
    "filed_date": "ISO date (YYYY-MM-DD) this was filed, or empty string"
}}

--- Document text (first ~2000 words) ---

{document_text}

--- End of text ---

JSON response:"""


def _regex_extract_cover_page(text: str) -> dict:
    """Best-effort regex extraction of identity fields from the 10-K cover page."""
    hints: dict = {}

    ticker_match = _TICKER_PATTERN.search(text)
    if ticker_match:
        hints["ticker"] = ticker_match.group(1).upper()

    cik_match = _CIK_PATTERN.search(text)
    if cik_match:
        hints["cik"] = cik_match.group(1)

    fy_end_match = _FISCAL_YEAR_END_PATTERN.search(text)
    if fy_end_match:
        hints["fiscal_year_end_raw"] = fy_end_match.group(1)

    return hints


def classify_filing(full_text: str) -> FilingClassificationResult:
    """Classify whether a parsed document is a 10-K annual report and extract
    its identifying metadata (company, ticker, fiscal year).

    Uses the first ~2000 words of the document (cover page + Item 1 start),
    regex-assisted, to make the determination and extraction in one LLM call.

    Args:
        full_text: The full markdown text from LiteParse parsing.

    Returns:
        FilingClassificationResult with verdict, confidence, reason, and
        best-effort FilingMetadata fields.
    """
    words = full_text.split()
    sample_text = " ".join(words[:2000])

    if not sample_text.strip():
        return FilingClassificationResult(
            is_10k=False,
            confidence=1.0,
            reason="Document is empty or contains no extractable text.",
        )

    regex_hints = _regex_extract_cover_page(sample_text)

    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.0,
        max_tokens=512,
    )

    prompt = CLASSIFICATION_PROMPT.format(
        regex_hints=json.dumps(regex_hints) if regex_hints else "(none found)",
        document_text=sample_text,
    )
    response = llm.invoke(prompt)

    try:
        data = json.loads(response.content)
        return FilingClassificationResult(
            is_10k=data.get("is_10k", False),
            confidence=data.get("confidence", 0.5),
            reason=data.get("reason", ""),
            company_name=data.get("company_name", ""),
            ticker=(data.get("ticker") or regex_hints.get("ticker", "")).upper(),
            cik=data.get("cik") or regex_hints.get("cik", ""),
            fiscal_year=data.get("fiscal_year"),
            period_end=data.get("period_end", ""),
            filed_date=data.get("filed_date", ""),
        )
    except (json.JSONDecodeError, KeyError):
        return FilingClassificationResult(
            is_10k=False,
            confidence=0.0,
            reason=(
                f"Classification failed — could not parse LLM response: "
                f"{response.content[:200]}"
            ),
        )


def to_filing_metadata(result: FilingClassificationResult) -> FilingMetadata:
    """Convert a passed classification result into FilingMetadata for downstream use."""
    return FilingMetadata(
        company_name=result.company_name,
        ticker=result.ticker,
        cik=result.cik,
        fiscal_year=result.fiscal_year or 0,
        period_end=result.period_end,
        filed_date=result.filed_date,
    )


class FilingRejectedError(Exception):
    """Raised when a document fails the 10-K classification gate."""

    def __init__(self, result: FilingClassificationResult):
        self.result = result
        super().__init__(
            f"Document rejected: not a 10-K annual report. "
            f"confidence: {result.confidence:.0%}. "
            f"Reason: {result.reason}"
        )
