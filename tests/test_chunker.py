# ruff: noqa: E501
"""Tests for chunker.py's table extraction fidelity and chunk<->table linking."""

import logging

from src.ingestion.chunker import _extract_tables, _rescue_orphan_rows, chunk_document
from src.ingestion.models import FilingMetadata, ParsedDocument, ParsedPage

FILING = FilingMetadata(
    company_name="Acme Corp",
    ticker="ACME",
    fiscal_year=2024,
)


def test_extract_tables_preserves_empty_cells():
    markdown = "| Header A | Header B | Header C |\n| --- | --- | --- |\n| Value1 |  | Value3 |"

    tables = _extract_tables(markdown)

    assert len(tables) == 1
    _, _, raw_text = tables[0]
    assert "| Value1 |  | Value3 |" in raw_text


def test_extract_tables_captures_two_line_table():
    markdown = "| A | B |\n| --- | --- |"

    tables = _extract_tables(markdown)

    assert len(tables) == 1


def test_extract_tables_keeps_ragged_row_attached():
    # The third line has no trailing "|" (a wrapped-cell artifact) — it must
    # still be treated as part of the same table, not split into two blocks.
    markdown = "| A | B |\n| --- | --- |\n| 1 | 2\n| 3 | 4 |"

    tables = _extract_tables(markdown)

    assert len(tables) == 1
    _, _, raw_text = tables[0]
    assert raw_text.count("\n") == 3


def _make_document(page_markdown: str, expected_table_count: int = 0) -> ParsedDocument:
    page = ParsedPage(
        page_number=1,
        text=page_markdown,
        markdown=page_markdown,
        expected_table_count=expected_table_count,
    )
    return ParsedDocument(
        file_name="acme_10k.pdf",
        file_path="",
        full_text=page_markdown,
        pages=[page],
        total_pages=1,
    )


def test_chunk_table_ids_links_prose_chunk_to_co_located_table():
    page_markdown = (
        "Item 7. Management's Discussion and Analysis\n"
        "The company discusses results of operations and liquidity in detail below.\n\n"
        "| Revenue | Cost | Net Income |\n"
        "| --- | --- | --- |\n"
        "| 100 | 60 | 40 |\n"
    )
    document = _make_document(page_markdown)

    chunks, tables = chunk_document(document, FILING)

    assert len(tables) == 1
    prose_chunks = [c for c in chunks if c.table_ids]
    assert prose_chunks, "expected at least one prose chunk linked to the table"
    assert prose_chunks[0].table_ids == [tables[0].table_id]


def test_chunk_document_warns_when_table_capture_falls_short(caplog):
    # expected_table_count says LiteParse detected a table on this page, but
    # the markdown has no pipe-table at all — the miss-detector should fire.
    page_markdown = "Item 7. Management's Discussion and Analysis\n" + "word " * 20
    document = _make_document(page_markdown, expected_table_count=1)

    with caplog.at_level(logging.WARNING, logger="src.ingestion.chunker"):
        chunk_document(document, FILING)

    assert any("LiteParse's layout pass detected" in record.message for record in caplog.records)


# Regression fixture: LiteParse's actual markdown output for Apple's FY2025
# 10-K consolidated balance sheet page. LiteParse renders certain rows as bare
# prose with no pipe syntax at all — the first row of each subsection (the
# only row carrying a leading "$") and singly-ruled subtotal rows — which
# _rescue_orphan_rows must splice back into the table they belong to.
APPLE_BALANCE_SHEET_MARKDOWN = """\
**Apple Inc. CONSOLIDATED BALANCE SHEETS**

(In millions, except number of shares, which are reflected in thousands, and par value)

### September 27, September 28, 2025 2024

### ASSETS:

Current assets:

Cash and cash equivalents $ 35,934 $ 29,943

| Marketable securities | 18,763 | 35,228 |
|---|---|---|
| Accounts receivable, net | 39,777 | 33,410 |
| Vendor non-trade receivables | 33,180 | 32,833 |
| Inventories | 5,718 | 7,286 |
| Other current assets | 14,585 | 14,287 |

Total current assets 147,957 152,987

Non-current assets:

| Marketable securities | 77,723 | 91,479 |
|---|---|---|
| Property, plant and equipment, net | 49,834 | 45,680 |
| Other non-current assets | 83,727 | 74,834 |
| Total non-current assets | 211,284 | 211,993 |
| Total assets | 359,241 $ | 364,980 |

### LIABILITIES AND SHAREHOLDERS' EQUITY:

Current liabilities:

Accounts payable $ 69,860 $ 68,960

| Other current liabilities | 66,387 | 78,304 |
|---|---|---|
| Deferred revenue | 9,055 | 8,249 |
| Commercial paper | 7,979 | 9,967 |
| Term debt | 12,350 | 10,912 |

Total current liabilities 165,631 176,392

Non-current liabilities:

| Term debt | 78,328 | 85,750 |
|---|---|---|
| Other non-current liabilities | 41,549 | 45,888 |
| Total non-current liabilities | 119,877 | 131,638 |
| Total liabilities | 285,508 | 308,030 |

Commitments and contingencies

Shareholders' equity:

Common stock and additional paid-in capital, $0.00001 par value: 50,400,000 shares authorized; 14,773,260

| and 15,116,786 shares issued and outstanding, respectively | 93,568 | 83,276 |
|---|---|---|
| Accumulated deficit | (14,264) | (19,154) |
| Accumulated other comprehensive loss | (5,571) | (7,172) |
| Total shareholders' equity | 73,733 | 56,950 |
| Total liabilities and shareholders' equity | 359,241 $ | 364,980 |
"""


def test_rescue_orphan_rows_recovers_apple_balance_sheet():
    lines = APPLE_BALANCE_SHEET_MARKDOWN.split("\n")
    tables = _extract_tables(APPLE_BALANCE_SHEET_MARKDOWN)

    rescued, consumed = _rescue_orphan_rows(lines, tables)

    assert len(rescued) == len(tables) == 5
    assert len(consumed) == 5  # the 5 bare-prose rows below

    full_text = "\n\n".join(text for _, _, text in rescued)
    for expected_row in [
        "Cash and cash equivalents $ 35,934 $ 29,943",
        "Total current assets 147,957 152,987",
        "Accounts payable $ 69,860 $ 68,960",
        "Total current liabilities 165,631 176,392",
        "Common stock and additional paid-in capital, $0.00001 par value: "
        "50,400,000 shares authorized; 14,773,260",
    ]:
        assert expected_row in full_text, f"missing rescued row: {expected_row!r}"

    # Section boundaries route the row forward, not backward: "Accounts
    # payable" belongs to the liabilities table (2), not the assets table (1).
    assert "Accounts payable" in rescued[2][2]
    assert "Accounts payable" not in rescued[1][2]
    # No boundary crossed since the previous table ended: "Total current
    # assets" is a subtotal of that same block, attached backward.
    assert "Total current assets" in rescued[0][2]
