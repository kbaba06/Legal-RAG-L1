"""Gradio UI for the 10-K Filing RAG system — Ingest filings and ask questions."""

import gradio as gr

from src.graph.graph import query
from src.ingestion.classifier import FilingRejectedError
from src.ingestion.pipeline import FilingAlreadyIngestedError, ingest_pdf

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

chat_history: list[dict] = []


# ---------------------------------------------------------------------------
# Ingestion handler
# ---------------------------------------------------------------------------

def handle_upload(file) -> str:
    """Handle PDF upload, classify, and ingest."""
    if file is None:
        return "No file uploaded."

    file_path = file.name if hasattr(file, "name") else str(file)

    if not file_path.lower().endswith(".pdf"):
        return "Only PDF files are supported."

    try:
        result = ingest_pdf(file_path)
    except FilingRejectedError as e:
        return (
            f"**Filing Rejected**\n\n"
            f"This file was not recognized as a 10-K annual report.\n\n"
            f"- **Confidence:** {e.result.confidence:.0%}\n"
            f"- **Reason:** {e.result.reason}"
        )
    except FilingAlreadyIngestedError as e:
        return (
            f"**Already Ingested**\n\n"
            f"{e.filing.company_name} ({e.filing.ticker}) FY{e.filing.fiscal_year} "
            f"is already in the system."
        )
    except FileNotFoundError:
        return "File not found. Please try uploading again."
    except Exception as e:
        return f"Ingestion failed: {str(e)}"

    filing = result["filing_metadata"]
    graph_stats = result["graph_stats"]

    return (
        f"**Filing Ingested Successfully**\n\n"
        f"| Field | Value |\n"
        f"|-------|-------|\n"
        f"| File | {result['file_name']} |\n"
        f"| Company | {filing['company_name']} ({filing['ticker']}) |\n"
        f"| Fiscal Year | {filing['fiscal_year']} |\n"
        f"| Classification confidence | {result['classification_confidence']:.0%} |\n"
        f"| Pages | {result['total_pages']} |\n"
        f"| Narrative chunks | {result['total_chunks']} |\n"
        f"| Tables extracted | {result['tables_extracted']} |\n"
        f"| Vectors stored (Qdrant) | {result['points_upserted']} |\n"
        f"| Tables linked (Neo4j) | {graph_stats['tables_upserted']} |"
    )


# ---------------------------------------------------------------------------
# Chat handler
# ---------------------------------------------------------------------------

def handle_chat(message: str, history: list[list[str]]) -> str:
    """Handle a user question through the RAG pipeline."""
    if not message.strip():
        return "Please enter a question."

    try:
        result = query(message)
    except Exception as e:
        return f"Error: {str(e)}"

    answer = result["answer"]

    if result.get("citations"):
        answer += "\n\n---\n**Sources:**\n"
        for i, cite in enumerate(result["citations"], 1):
            section = cite.section_title or "N/A"
            item = f" (Item {cite.item_number})" if cite.item_number else ""
            tag = " [graph]" if cite.chunk_type == "graph_fact" else ""
            answer += f"\n{i}. **{cite.document_name}** — {section}{item}{tag}"

    if not result.get("is_grounded"):
        answer += "\n\n_Note: This answer may not be fully grounded in the source documents._"

    return answer


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    """Build the Gradio interface."""
    with gr.Blocks(
        title="10-K Filing RAG — Filing Q&A",
        theme=gr.themes.Soft(),
    ) as app:
        gr.Markdown(
            """
            # 10-K Filing RAG
            Upload SEC Form 10-K annual reports and ask questions about them —
            business narrative, risk factors, and financial trends/comparisons
            across companies and fiscal years.
            """
        )

        with gr.Tabs():
            with gr.TabItem("Upload Filings"):
                gr.Markdown("Upload a 10-K PDF filing to ingest into the system.")

                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="Upload 10-K PDF",
                            file_types=[".pdf"],
                            type="filepath",
                        )
                        upload_btn = gr.Button("Ingest Filing", variant="primary")

                    with gr.Column(scale=2):
                        upload_output = gr.Markdown(
                            label="Result",
                            value="Upload a 10-K PDF to get started.",
                        )

                upload_btn.click(
                    fn=handle_upload,
                    inputs=[file_input],
                    outputs=[upload_output],
                )

            with gr.TabItem("Ask Questions"):
                gr.Markdown(
                    "Ask questions about your ingested 10-K filings — narrative "
                    "(business, risk factors), financial trends, or company comparisons."
                )

                gr.ChatInterface(
                    fn=handle_chat,
                    examples=[
                        "What risk factors does the company disclose?",
                        "How did revenue change from 2022 to 2024?",
                        "Compare gross margin across companies for the latest fiscal year",
                    ],
                    title="",
                )

        gr.Markdown(
            """
            ---
            *Powered by LangGraph • Groq (gpt-oss-120b) • Jina AI • Qdrant • Neo4j • LiteParse*
            """,
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
