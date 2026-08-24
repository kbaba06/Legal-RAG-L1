"""Main entry point for the 10-K Filing RAG application."""

from pathlib import Path

from src.graph.graph import query
from src.ingestion.classifier import FilingRejectedError
from src.ingestion.pipeline import FilingAlreadyIngestedError, ingest_pdf


def ingest(file_path: str) -> dict:
    """Ingest a 10-K PDF filing into the RAG system.

    Args:
        file_path: Path to the PDF file to ingest.

    Returns:
        Ingestion stats dict.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported. Got: {path.suffix}")

    return ingest_pdf(path)


def ask(question: str, history: list[dict] | None = None) -> dict:
    """Ask a question about ingested 10-K filings.

    Args:
        question: Natural language question.
        history: Optional chat history for multi-turn context.

    Returns:
        Dict with 'answer', 'citations', 'is_grounded', 'query_type'.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty")

    return query(question, chat_history=history)


# ---------------------------------------------------------------------------
# CLI interface
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  Ingest:  python -m src.main ingest <path_to_10k_pdf>")
        print("  Query:   python -m src.main ask \"<your question>\"")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        if len(sys.argv) < 3:
            print("Error: provide a PDF file path")
            sys.exit(1)
        try:
            result = ingest(sys.argv[2])
        except FilingRejectedError as e:
            print(f"\n✗ Filing rejected: {e.result.reason}")
            print(f"  Confidence: {e.result.confidence:.0%}")
            print("\n  This system only accepts SEC Form 10-K annual reports.")
            sys.exit(1)
        except FilingAlreadyIngestedError as e:
            print(
                f"\n✗ Already ingested: {e.filing.company_name} ({e.filing.ticker}) "
                f"FY{e.filing.fiscal_year}"
            )
            sys.exit(1)
        print("\n✓ Ingestion complete:")
        for key, val in result.items():
            print(f"  {key}: {val}")

    elif command == "ask":
        if len(sys.argv) < 3:
            print("Error: provide a question")
            sys.exit(1)
        question = " ".join(sys.argv[2:])
        print(f"\nQuery: {question}\n")
        result = ask(question)
        print(f"Answer:\n{result['answer']}\n")
        print(f"Grounded: {result['is_grounded']}")
        print(f"Query type: {result['query_type']}")
        if result["citations"]:
            print("\nSources:")
            for i, cite in enumerate(result["citations"], 1):
                print(f"  [{i}] {cite.document_name} — {cite.section_title}")
    else:
        print(f"Unknown command: {command}")
        print("Use 'ingest' or 'ask'")
        sys.exit(1)
