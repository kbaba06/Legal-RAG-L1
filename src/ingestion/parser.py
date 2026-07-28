"""PDF parsing using LiteParse with markdown output for table preservation."""

from pathlib import Path

from liteparse import LiteParse

from src.ingestion.models import ParsedDocument, ParsedPage


def _expected_table_count(page) -> int:
    """Lower-bound estimate of tables LiteParse's own layout pass detected on
    this page. `max(...)`, not a sum: text_table_run_count can double-count
    ruled tables (see LayoutComplexityStats docstring), so summing would
    produce false-positive "missed table" warnings in chunker.py."""
    layout = getattr(page.complexity, "layout", None) if page.complexity else None
    if layout is None:
        return 0
    return max(layout.ruled_table_count, layout.text_table_run_count)


def parse_pdf(file_path: str | Path) -> ParsedDocument:
    """Parse a PDF file into structured markdown using LiteParse.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ParsedDocument with markdown text and page-level data.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    parser = LiteParse(
        output_format="markdown",
        ocr_enabled=True,
        ocr_language="eng",
        extract_links=True,
        image_mode="off",
        include_complexity=True,
    )

    result = parser.parse(str(file_path))

    pages = []
    for page in result.pages:
        pages.append(
            ParsedPage(
                page_number=page.page_num,
                text=page.text if hasattr(page, "text") else "",
                markdown=page.markdown if hasattr(page, "markdown") else "",
                expected_table_count=_expected_table_count(page),
            )
        )

    return ParsedDocument(
        file_name=file_path.name,
        file_path=str(file_path),
        full_text=result.text,
        pages=pages,
        total_pages=len(pages),
    )


def parse_pdf_bytes(file_bytes: bytes, file_name: str) -> ParsedDocument:
    """Parse PDF from raw bytes (useful for uploads).

    Args:
        file_bytes: Raw PDF bytes.
        file_name: Original file name for metadata.

    Returns:
        ParsedDocument with markdown text and page-level data.
    """
    parser = LiteParse(
        output_format="markdown",
        ocr_enabled=True,
        ocr_language="eng",
        extract_links=True,
        image_mode="off",
        include_complexity=True,
    )

    result = parser.parse(file_bytes)

    pages = []
    for page in result.pages:
        pages.append(
            ParsedPage(
                page_number=page.page_num,
                text=page.text if hasattr(page, "text") else "",
                markdown=page.markdown if hasattr(page, "markdown") else "",
                expected_table_count=_expected_table_count(page),
            )
        )

    return ParsedDocument(
        file_name=file_name,
        file_path="",
        full_text=result.text,
        pages=pages,
        total_pages=len(pages),
    )
