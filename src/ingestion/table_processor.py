"""Best-effort table classification + summarization.

One LLM call per stitched table, replacing the old deterministic line-item
parser. Real 10-K tables are too inconsistently formatted by PDF-to-markdown
conversion (fragmented statements, plain-text figures, merged cells — see
chunker.py's docstring) for reliable deterministic column-parsing. Instead,
tables are kept as raw text and read by the LLM at query time; this module
just attaches a best-effort statement_type_guess + short summary as retrieval
hints — never as a hard include/exclude gate, so no table is ever dropped here.
"""

import json

from langchain_groq import ChatGroq

from src.config import settings
from src.ingestion.models import ExtractedTable

TABLE_PROCESSING_PROMPT = """You are labeling a table extracted from a 10-K annual report filing.
Given the raw table text below (from Item {item_number} of the filing), respond with ONLY a
JSON object:

{{
    "statement_type_guess": one of "Income Statement", "Balance Sheet", "Cash Flow",
        "Stockholders Equity", "Other",
    "summary": "one or two sentence plain-English summary of what this table shows"
}}

--- Table text ---

{table_text}

--- End of table ---

JSON response:"""


def _process_table(table: ExtractedTable) -> ExtractedTable:
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.0,
        max_tokens=256,
    )
    prompt = TABLE_PROCESSING_PROMPT.format(
        item_number=table.item_number,
        table_text=table.raw_text[:6000],
    )

    # A Groq API failure (timeout, rate limit, network blip) on any one table
    # must not abort ingestion for every other table in the filing — catch
    # broadly here alongside the JSON-decode fallback below, consistent with
    # this module's "never drop a table" guarantee.
    try:
        response = llm.invoke(prompt)
        data = json.loads(response.content)
        statement_type_guess = data.get("statement_type_guess") or "Other"
        summary = data.get("summary", "")
    except Exception:
        statement_type_guess = "Other"
        summary = ""

    return table.model_copy(
        update={"statement_type_guess": statement_type_guess, "summary": summary}
    )


def process_tables(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    """Attach a best-effort statement type + summary to each extracted table,
    one LLM call per table. Never drops a table — this is metadata only."""
    return [_process_table(table) for table in tables]
