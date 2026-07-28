"""Structure-aware chunking for 10-K annual reports.

Processes each PDF page's own markdown (LiteParse's page.markdown, not the
whole-document full_text, since page boundaries don't map cleanly back onto
full_text) and carries "current Item" state across page boundaries, so every
chunk and table can be tagged with an exact page number. Tables are captured
as raw text — never parsed into structured line items, see table_processor.py
— and stitched together when multiple fragments land on the same page under
the same Item, since PDF-to-markdown conversion frequently splits one logical
financial statement into several small disconnected table blocks.
"""

import hashlib
import logging
import re

from src.ingestion.models import (
    ChunkType,
    DocumentChunk,
    ExtractedTable,
    FilingMetadata,
    ParsedDocument,
)

# Item numbers ordered so multi-character alternatives (1a, 7a, 9c, 10-16) are
# tried before their single-digit prefixes (1, 7, 9) in the regex alternation.
_ITEM_NUMBER_ALTS = (
    "1a|1b|1c|7a|9a|9b|9c|10|11|12|13|14|15|16|1|2|3|4|5|6|7|8|9"
)
# Item headings appear inconsistently across real filings: some as markdown
# headings (#/##/###), some as bold text (**Item N. Title**) depending on how
# the source PDF's font/weight was interpreted — both prefixes are matched,
# and the title capture stops at the first '*' so a bold-closing marker (or
# unrelated text sharing the same line, common after OCR) doesn't get pulled in.
ITEM_PATTERN = re.compile(
    rf"^\s*(?:#{{1,4}}\s*|\*{{1,3}})?item\s+({_ITEM_NUMBER_ALTS})\b\.?\s*[-–—:]?\s*([^\n*]*)",
    re.IGNORECASE | re.MULTILINE,
)

ITEM_TITLES: dict[str, str] = {
    "1": "Business",
    "1a": "Risk Factors",
    "1b": "Unresolved Staff Comments",
    "1c": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7a": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9a": "Controls and Procedures",
    "9b": "Other Information",
    "9c": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits, Financial Statement Schedules",
    "16": "Form 10-K Summary",
}

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

logger = logging.getLogger(__name__)


def _generate_chunk_id(document_id: str, content: str, index: int) -> str:
    """Generate a deterministic chunk ID."""
    hash_input = f"{document_id}:{index}:{content[:100]}"
    return hashlib.sha256(hash_input.encode()).hexdigest()[:16]


def _extract_tables(markdown_text: str) -> list[tuple[int, int, str]]:
    """Extract table blocks (contiguous markdown pipe-table lines) with their
    line positions.

    A line counts as part of a table if it has at least 2 pipe characters
    anywhere in it, not just a strict leading/trailing "|" — a ragged row (a
    wrapped cell pushing content past the closing pipe is common in
    PDF-to-markdown conversion) would otherwise fail a strict check, get
    misclassified as prose, and get pulled out of its table, breaking column
    alignment for the surrounding rows. The 2-line minimum (rather than 3)
    keeps a genuine header+separator-only table (data row starting on the
    next page fragment) or a minimal 2-row table from being silently dropped.

    Returns:
        List of (start_line, end_line, table_text) tuples.
    """
    tables = []
    lines = markdown_text.split("\n")
    in_table = False
    table_start = 0
    table_lines: list[str] = []

    for i, line in enumerate(lines):
        is_table_line = line.count("|") >= 2

        if is_table_line and not in_table:
            in_table = True
            table_start = i
            table_lines = [line]
        elif is_table_line and in_table:
            table_lines.append(line)
        elif not is_table_line and in_table:
            if len(table_lines) >= 2:
                tables.append((table_start, i - 1, "\n".join(table_lines)))
            in_table = False
            table_lines = []

    if in_table and len(table_lines) >= 2:
        tables.append((table_start, len(lines) - 1, "\n".join(table_lines)))

    return tables


# A financial-statement row LiteParse rendered as bare prose instead of pipe
# syntax — a label followed by two (or more) $/numeric-looking values, e.g.
# "Cash and cash equivalents $ 35,934 $ 29,943" or "Total current assets
# 147,957 152,987". Real 10-K statements do this for the first row of each
# subsection (the only row carrying a leading "$") and for singly-ruled
# subtotal rows — see _rescue_orphan_rows.
_NUMERIC_TOKEN = r"\(?-?\$?\s?\d[\d,]*(?:\.\d+)?\)?"
_ORPHAN_ROW_PATTERN = re.compile(rf"^\s*\S.*\S\s+{_NUMERIC_TOKEN}\s+{_NUMERIC_TOKEN}\s*$")
# A bare subsection label with no digits, e.g. "Current assets:", "Non-current
# liabilities:", "Shareholders' equity:" — signals a new statement section
# started, even when it isn't rendered as a markdown heading.
_SECTION_BOUNDARY_PATTERN = re.compile(r"^\s*[A-Za-z][A-Za-z '\-]*:\s*$")


def _rescue_orphan_rows(
    lines: list[str], tables: list[tuple[int, int, str]]
) -> tuple[list[tuple[int, int, str]], set[int]]:
    """Splice orphan financial-statement rows (see _ORPHAN_ROW_PATTERN) into
    whichever adjacent captured table block they actually belong to, instead
    of leaving them as ordinary prose — where that row/line would never reach
    the Table node in Neo4j at all.

    A rescued row attaches to the table block AFTER it if a section boundary
    (a markdown heading, or a bare "Label:" line) was crossed since the
    previous table ended; otherwise it attaches to the table block BEFORE it,
    as a subtotal continuing that same block. A wrapped row label that lands
    on its own line right before a table (that table's first physical line
    starting mid-sentence, e.g. "and 15,116,786 shares issued...") is rescued
    the same way, keyed off the next table's first line starting lowercase.

    Returns the tables with rescued text spliced in, plus the set of line
    indices consumed, so the caller can exclude them from the prose chunk
    text (otherwise the same row would double up in both places).
    """
    if not tables:
        return tables, set()

    texts = [text for _, _, text in tables]
    consumed: set[int] = set()
    n = len(tables)

    for k in range(n + 1):
        gap_start = tables[k - 1][1] + 1 if k > 0 else 0
        gap_end = tables[k][0] if k < n else len(lines)
        prev_idx = k - 1 if k > 0 else None
        next_idx = k if k < n else None
        crossed = False

        for i in range(gap_start, gap_end):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                continue
            if HEADING_PATTERN.match(line) or _SECTION_BOUNDARY_PATTERN.match(line):
                crossed = True
                continue
            if ITEM_PATTERN.match(line) or not _ORPHAN_ROW_PATTERN.match(line):
                continue

            if next_idx is not None and (crossed or prev_idx is None):
                texts[next_idx] = f"{stripped}\n{texts[next_idx]}"
            elif prev_idx is not None:
                texts[prev_idx] = f"{texts[prev_idx]}\n{stripped}"
            else:
                continue
            consumed.add(i)

        if next_idx is not None:
            last_line_idx = next(
                (i for i in range(gap_end - 1, gap_start - 1, -1) if lines[i].strip()),
                None,
            )
            if last_line_idx is not None and last_line_idx not in consumed:
                first_cell = tables[next_idx][2].split("\n", 1)[0].lstrip("| ").strip()
                if first_cell[:1].islower():
                    stripped = lines[last_line_idx].strip()
                    texts[next_idx] = f"{stripped}\n{texts[next_idx]}"
                    consumed.add(last_line_idx)

    rescued_tables = [(tables[i][0], tables[i][1], texts[i]) for i in range(n)]
    return rescued_tables, consumed


def _split_page_by_items(
    page_markdown: str, carried_item_number: str, carried_item_title: str
) -> list[tuple[str, str, str]]:
    """Split one page's markdown into segments by Item-heading transitions,
    carrying forward the current item across pages (an Item's content
    routinely spans several pages).

    Returns:
        List of (item_number, item_title, segment_content) tuples.
    """
    lines = page_markdown.split("\n")
    segments: list[tuple[str, str, list[str]]] = []
    current_number, current_title = carried_item_number, carried_item_title
    current_lines: list[str] = []

    for line in lines:
        match = ITEM_PATTERN.match(line)
        if match:
            if current_lines:
                segments.append((current_number, current_title, current_lines))
            current_number = match.group(1).lower()
            trailing_title = match.group(2).strip()
            current_title = trailing_title or ITEM_TITLES.get(current_number, "")
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        segments.append((current_number, current_title, current_lines))

    return [(num, title, "\n".join(content_lines)) for num, title, content_lines in segments]


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks by token approximation (words).

    Uses word-boundary splitting to avoid cutting mid-word.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        if chunk_text.strip():
            chunks.append(chunk_text)
        start = end - chunk_overlap
        if start <= (end - chunk_size):
            break

    return chunks


def chunk_document(
    document: ParsedDocument,
    filing: FilingMetadata,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple[list[DocumentChunk], list[ExtractedTable]]:
    """Chunk a parsed 10-K page-by-page into narrative prose chunks and raw
    tables, tagging each with an exact page number.

    Strategy:
    1. Process each page's own markdown independently, carrying "current
       Item" state across pages (an Item's content routinely spans several
       pages).
    2. Within each page, detect Item-heading transitions, locate table
       blocks, and chunk the remaining prose.
    3. Tables are captured as raw text and stitched together when multiple
       fragments land on the same page under the same Item — one logical
       financial statement is frequently split into several small
       disconnected table blocks by PDF-to-markdown conversion. Classifying
       what kind of table it is (and summarizing it) happens later, in
       table_processor.py — not here, and never as a hard include/exclude gate.
    4. Some rows LiteParse renders as bare prose rather than pipe syntax at
       all (typically a subsection's first row and singly-ruled subtotal
       rows) are rescued back into the adjacent table block — see
       _rescue_orphan_rows — instead of silently surviving only as narrative
       text disconnected from the table they belong to.
    5. Every prose chunk is back-linked (`chunk.table_ids`) to the table
       stitched onto the same page/item, if any — see the end of this
       function — so retrieval can fetch the full table from Neo4j whenever a
       chunk referencing it comes back from search.

    Args:
        document: Parsed document from LiteParse (needs per-page markdown).
        filing: Identity metadata for this filing (company, ticker, fiscal year).
        chunk_size: Target chunk size in words.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Tuple of (prose DocumentChunks for Qdrant, ExtractedTables for
        table_processor.py / Neo4j).
    """
    document_id = filing.filing_id
    chunks: list[DocumentChunk] = []
    raw_table_fragments: list[tuple[str, int, str]] = []  # (item_number, page_number, text)
    chunk_index = 0

    current_item_number = ""
    current_item_title = ""

    for page in document.pages:
        page_markdown = page.markdown or page.text
        if not page_markdown.strip():
            continue

        segments = _split_page_by_items(page_markdown, current_item_number, current_item_title)
        page_tables_captured = 0

        for item_number, item_title, segment_content in segments:
            current_item_number, current_item_title = item_number, item_title
            if not segment_content.strip():
                continue

            lines = segment_content.split("\n")
            tables, rescued_line_indices = _rescue_orphan_rows(
                lines, _extract_tables(segment_content)
            )
            page_tables_captured += len(tables)
            table_positions = set(rescued_line_indices)
            for start, end, table_text in tables:
                table_positions.update(range(start, end + 1))
                raw_table_fragments.append((item_number, page.page_number, table_text))

            prose_lines = [
                line
                for i, line in enumerate(lines)
                if i not in table_positions
                and not HEADING_PATTERN.match(line)
                and not ITEM_PATTERN.match(line)
            ]
            prose_text = "\n".join(prose_lines).strip()

            # Skip segments with no real body text (e.g. a page break that's
            # just an Item heading with its content starting on the next page).
            if len(prose_text.split()) < 5:
                continue

            text_chunks = _chunk_text(prose_text, chunk_size, chunk_overlap)
            for text_chunk in text_chunks:
                chunk_id = _generate_chunk_id(document_id, text_chunk, chunk_index)
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=filing.company_name,
                        ticker=filing.ticker,
                        fiscal_year=filing.fiscal_year,
                        content=text_chunk,
                        chunk_type=ChunkType.PROSE,
                        section_title=item_title,
                        item_number=item_number,
                        page_number=page.page_number,
                    )
                )
                chunk_index += 1

        if page_tables_captured < page.expected_table_count:
            logger.warning(
                "%s p.%d: LiteParse's layout pass detected %d table(s) but only %d were "
                "captured — check the source PDF for a table that may have been missed.",
                document_id,
                page.page_number,
                page.expected_table_count,
                page_tables_captured,
            )

    # Stitch same-page/same-item table fragments into one logical table.
    stitched_order: list[tuple[str, int]] = []
    stitched_fragments: dict[tuple[str, int], list[str]] = {}
    for item_number, page_number, table_text in raw_table_fragments:
        key = (item_number, page_number)
        if key not in stitched_fragments:
            stitched_fragments[key] = []
            stitched_order.append(key)
        stitched_fragments[key].append(table_text)

    extracted_tables = [
        ExtractedTable(
            table_id=f"{document_id}_t{i + 1}",
            raw_text="\n\n".join(stitched_fragments[key]),
            page_number=key[1],
            item_number=key[0],
        )
        for i, key in enumerate(stitched_order)
    ]

    # Link each prose chunk to the table(s) stitched onto the same page/item,
    # so retrieval can pull in a co-located table even when the hit was the
    # surrounding narrative, not the table's own summary chunk.
    table_id_by_key = {
        (table.item_number, table.page_number): table.table_id for table in extracted_tables
    }
    for chunk in chunks:
        table_id = table_id_by_key.get((chunk.item_number, chunk.page_number))
        if table_id:
            chunk.table_ids = [table_id]

    return chunks, extracted_tables
