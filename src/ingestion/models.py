"""Data models for the ingestion pipeline."""

from enum import Enum

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    """Type of content in a chunk stored in Qdrant."""

    PROSE = "prose"
    TABLE_SUMMARY = "table_summary"


class ParsedPage(BaseModel):
    """A single parsed page from a document.

    `markdown` is LiteParse's per-page markdown rendering (headings, bold,
    tables) — used for chunking so page_number can be tracked exactly, since
    `ParsedDocument.full_text` doesn't cleanly decompose back into pages.
    `text` is the raw unformatted per-page text, kept for reference.
    """

    page_number: int
    text: str
    markdown: str = ""
    # Best-effort lower bound on how many tables LiteParse's own layout pass
    # detected on this page (max(ruled_table_count, text_table_run_count) from
    # ParsedPage.complexity, when available) — used by chunker.py to flag pages
    # where our own pipe-block capture found fewer tables than expected.
    expected_table_count: int = 0


class ParsedDocument(BaseModel):
    """Complete parsed document output from LiteParse."""

    file_name: str
    file_path: str
    full_text: str
    pages: list[ParsedPage]
    total_pages: int


class DocumentChunk(BaseModel):
    """A chunk of content ready for embedding and storage in Qdrant.

    `document_id` is the owning filing's `filing_id` (ticker_fiscalyear);
    `document_name` is the company name for citation display; `ticker` and
    `fiscal_year` are stamped from FilingMetadata at chunk-creation time so
    Qdrant can filter by company/year without a second pass. `page_number` is
    the exact PDF page this chunk came from (see ParsedPage.markdown).

    `table_ids` cross-references the Neo4j Table node(s) this chunk is linked
    to — for a prose chunk, the table(s) stitched on the same page/item (see
    chunker.py); for a table-summary chunk, the single table it summarizes.
    Lets retrieval fetch the full raw table from Neo4j whenever a chunk that
    references it comes back from search, not just when the table's own
    summary chunk is the hit.
    """

    chunk_id: str
    document_id: str
    document_name: str
    ticker: str = ""
    fiscal_year: int = 0
    content: str
    chunk_type: ChunkType = ChunkType.PROSE
    section_title: str = ""
    item_number: str = ""
    page_number: int = 0
    parent_chunk_id: str | None = None
    table_ids: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class EmbeddedChunk(BaseModel):
    """A chunk with its dense and sparse vector representations."""

    chunk: DocumentChunk
    dense_vector: list[float]
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)


class FilingMetadata(BaseModel):
    """Identifying metadata for a single 10-K filing, extracted from the cover page.

    `ticker` is the natural key for Company identity, not `cik`: CIK is an EDGAR
    submission-header field, not reliably present in a PDF's visible body text,
    whereas the ticker symbol is required on the cover page's "Title of each
    class / Trading Symbol / Name of exchange" table for any Section 12(b)
    registrant. `cik` is kept as best-effort metadata only (often empty).
    """

    company_name: str
    ticker: str
    cik: str = ""
    fiscal_year: int
    period_end: str = ""
    filed_date: str = ""

    @property
    def filing_id(self) -> str:
        return f"{self.ticker}_{self.fiscal_year}"


class ExtractedTable(BaseModel):
    """A table extracted from the filing, kept as raw text rather than parsed
    into structured line items — real-world 10-K tables are fragmented and
    inconsistently formatted by PDF-to-markdown conversion (a single statement
    is often split into several small disconnected table fragments, sometimes
    on the same page, sometimes with plain-text figures that aren't even in
    table form), which made deterministic column-parsing unreliable. Instead,
    the raw text is handed to the LLM at query time to read and compute from.

    `statement_type_guess` and `summary` are best-effort (one LLM call per
    table in table_processor.py) — used as retrieval/filtering hints, never as
    a hard gate that could silently drop a table the way the old
    financial_extractor.py's classification gate did.
    """

    table_id: str
    raw_text: str
    page_number: int
    item_number: str
    statement_type_guess: str = ""  # e.g. "Income Statement", "Balance Sheet", "Other"
    summary: str = ""
