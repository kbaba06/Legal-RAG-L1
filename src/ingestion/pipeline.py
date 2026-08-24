"""End-to-end ingestion pipeline for 10-K filings:

Parse -> Classify -> Reject if already ingested -> Chunk (prose + raw tables,
page-tagged, cross-linked via table_ids) -> Process tables (best-effort type
+ summary) -> Embed prose + table summaries -> Upsert to Qdrant -> Upsert to
Neo4j.

The already-ingested check runs right after classification (filing_id is
just ticker + fiscal_year, known as soon as the cover page is parsed) so a
duplicate upload is rejected before any of the expensive chunking/
table-processing/embedding work, not after.

Tables are kept as raw text in Neo4j (Company -> FiscalYear -> Table), not
parsed into structured line items — see chunker.py / table_processor.py
docstrings for why. A table-summary chunk for each table also goes into
Qdrant so tables are reachable by semantic search, cross-referenced to their
Neo4j Table node via table_ids (also carried on any prose chunk sharing that
table's page/item — see chunker.py).
"""

from pathlib import Path

from src.ingestion.chunker import chunk_document
from src.ingestion.classifier import (
    FilingRejectedError,
    classify_filing,
    to_filing_metadata,
)
from src.ingestion.embeddings import embed_chunks
from src.ingestion.graph_store import (
    create_constraints,
    filing_exists,
    get_neo4j_driver,
    upsert_filing_graph,
)
from src.ingestion.models import ChunkType, DocumentChunk, ExtractedTable, FilingMetadata
from src.ingestion.parser import parse_pdf, parse_pdf_bytes
from src.ingestion.table_processor import process_tables
from src.ingestion.vectorstore import create_collection, get_qdrant_client, upsert_chunks


class FilingAlreadyIngestedError(Exception):
    """Raised when a filing with this ticker + fiscal_year is already present
    in Neo4j. Checked right after classification — before any of the
    expensive chunking/table-processing/embedding work runs — rather than
    silently re-doing (or silently skipping) that work."""

    def __init__(self, filing: FilingMetadata):
        self.filing = filing
        super().__init__(
            f"{filing.company_name} ({filing.ticker}) FY{filing.fiscal_year} "
            "is already ingested."
        )


def _table_to_summary_chunk(table: ExtractedTable, filing: FilingMetadata) -> DocumentChunk:
    """Wrap a processed table's summary as a DocumentChunk so it flows through
    the normal embed/upsert path into Qdrant, cross-referenced to its Neo4j
    Table node via table_ids."""
    content = table.summary or table.raw_text[:500]
    return DocumentChunk(
        chunk_id=f"{table.table_id}_summary",
        document_id=filing.filing_id,
        document_name=filing.company_name,
        ticker=filing.ticker,
        fiscal_year=filing.fiscal_year,
        content=content,
        chunk_type=ChunkType.TABLE_SUMMARY,
        section_title=table.statement_type_guess or "Table",
        item_number=table.item_number,
        page_number=table.page_number,
        table_ids=[table.table_id],
    )


def _run_pipeline(document, verbose: bool) -> dict:
    """Shared orchestration for both ingest_pdf and ingest_pdf_bytes."""

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    neo4j_driver = get_neo4j_driver()
    try:
        log("[1/5] Classifying filing...")
        classification = classify_filing(document.full_text)
        log(
            f"       -> is_10k={classification.is_10k} "
            f"(confidence: {classification.confidence:.0%})"
        )
        if not classification.is_10k:
            raise FilingRejectedError(classification)
        filing = to_filing_metadata(classification)
        log(f"       accepted: {filing.company_name} ({filing.ticker}) FY{filing.fiscal_year}")

        if filing_exists(filing.filing_id, neo4j_driver):
            raise FilingAlreadyIngestedError(filing)

        log("[2/5] Chunking by page/Item structure...")
        prose_chunks, tables = chunk_document(document, filing)
        log(f"       -> {len(prose_chunks)} prose chunks, {len(tables)} tables (post-stitch)")

        log("[3/5] Processing tables (best-effort type + summary)...")
        tables = process_tables(tables)
        log(f"       -> {len(tables)} tables labeled")

        log("[4/5] Embedding prose + table-summary chunks (Jina dense + BM25 sparse)...")
        table_summary_chunks = [_table_to_summary_chunk(t, filing) for t in tables]
        all_chunks = prose_chunks + table_summary_chunks
        embedded = embed_chunks(all_chunks)
        log(f"       -> {len(embedded)} vectors computed")

        qdrant_client = get_qdrant_client()
        create_collection(qdrant_client)
        points_upserted = upsert_chunks(embedded, qdrant_client)
        log(f"       -> {points_upserted} points stored in Qdrant")

        log("[5/5] Upserting graph to Neo4j...")
        create_constraints(neo4j_driver)
        graph_stats = upsert_filing_graph(filing, tables, neo4j_driver)
        log(f"       -> {graph_stats['tables_upserted']} tables linked in graph")
    finally:
        neo4j_driver.close()

    return {
        "file_name": document.file_name,
        "filing_metadata": filing.model_dump(),
        "classification_confidence": classification.confidence,
        "total_pages": document.total_pages,
        "total_chunks": len(prose_chunks),
        "tables_extracted": len(tables),
        "points_upserted": points_upserted,
        "graph_stats": graph_stats,
    }


def ingest_pdf(
    file_path: str | Path,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> dict:
    """Run the full ingestion pipeline for a 10-K PDF file on disk.

    Args:
        file_path: Path to the PDF file.
        chunk_size: Target words per prose chunk.
        chunk_overlap: Word overlap between chunks.

    Returns:
        Dict with ingestion stats (see _run_pipeline).
    """
    print(f"Parsing: {file_path}")
    document = parse_pdf(file_path)
    print(f"  -> {document.total_pages} pages, {len(document.full_text)} chars")
    return _run_pipeline(document, verbose=True)


def ingest_pdf_bytes(
    file_bytes: bytes,
    file_name: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> dict:
    """Run ingestion pipeline from raw PDF bytes (e.g. a Gradio upload).

    Args:
        file_bytes: Raw PDF content.
        file_name: Original file name for metadata.
        chunk_size: Target words per prose chunk.
        chunk_overlap: Word overlap between chunks.

    Returns:
        Dict with ingestion stats (see _run_pipeline).
    """
    document = parse_pdf_bytes(file_bytes, file_name)
    return _run_pipeline(document, verbose=False)
