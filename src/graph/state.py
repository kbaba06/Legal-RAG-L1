"""LangGraph state definition for the RAG pipeline."""

from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """Result of query analysis step."""

    original_query: str
    is_multi_document: bool = False  # spans multiple company/fiscal-year filings
    query_intent: Literal["narrative", "quantitative", "hybrid"] = "narrative"
    target_companies: list[str] = Field(default_factory=list)  # raw LLM mentions, e.g. "Acme"
    target_fiscal_years: list[str] = Field(default_factory=list)  # e.g. ["2022", "2023"]
    target_items: list[str] = Field(default_factory=list)  # e.g. ["1A", "7"]
    target_concepts: list[str] = Field(default_factory=list)  # e.g. ["R&D expense"]
    query_variants: list[str] = Field(default_factory=list)
    query_type: Literal["factual", "comparative", "procedural", "definitional"] = "factual"


class Citation(BaseModel):
    """Source citation for an answer."""

    document_name: str
    section_title: str
    item_number: str = ""
    page_number: int = 0
    chunk_type: str = "prose"  # "prose" | "graph_fact"
    content_preview: str = ""


class GraphState(BaseModel):
    """State passed between LangGraph nodes.

    This is the central state object that flows through the graph.
    Each node reads from and writes to specific fields.
    """

    # Input
    query: str
    chat_history: list[dict] = Field(default_factory=list)

    # Query analysis
    analysis: QueryAnalysis | None = None

    # Retrieval (narrative path)
    retrieved_docs: list[dict] = Field(default_factory=list)
    reranked_docs: list[dict] = Field(default_factory=list)

    # Multi-doc specific
    sub_queries: list[dict] = Field(default_factory=list)  # [{query, company_filter, ...}]
    sub_results: list[list[dict]] = Field(default_factory=list)

    # Graph path (quantitative queries)
    graph_results: list[dict] = Field(default_factory=list)
    # Tables fetched via table_ids on retrieved narrative chunks (see
    # nodes.py's fetch_related_tables) — kept separate from graph_results
    # (query_graph's direct answer) so the two nodes never race to write the
    # same state key in the same LangGraph superstep on the hybrid path.
    related_tables: list[dict] = Field(default_factory=list)
    active_path: Literal["narrative", "graph", "hybrid"] = "narrative"

    # Generation
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)

    # Control flow
    is_relevant: bool = True
    is_grounded: bool = True
    retry_count: int = 0
    max_retries: int = 1
