"""LangGraph RAG pipeline for 10-K filings — narrative (Qdrant) + graph (Neo4j) retrieval.

Graph structure:
    analyze_query -> [route by active_path] -> narrative | graph | hybrid

    Narrative:  retrieve (or decompose -> retrieve_multi) -> rerank
                -> fetch_related_tables -> grade_relevance
    Graph:      query_graph -> grade_relevance
    Hybrid:     both of the above fan out in the same superstep, converging at
                grade_relevance (safe join: related_tables vs graph_results are
                disjoint state keys)

    grade_relevance -> [relevant?] -> generate -> check_hallucination
    If not relevant and retries remain -> back to whichever path(s) were active
    If not grounded -> regenerate (retry-capped)
"""

from langgraph.graph import END, StateGraph

from src.graph.nodes import (
    analyze_query,
    check_hallucination,
    decompose_query,
    fetch_related_tables,
    generate,
    grade_relevance,
    query_graph,
    rerank,
    retrieve,
    retrieve_multi,
)
from src.graph.state import GraphState


def _route_after_analysis(state: GraphState) -> list[str] | str:
    """Route to narrative/graph/hybrid retrieval based on active_path (set by
    analyze_query). Hybrid returns a list so both branches run in one superstep."""
    path = state.active_path
    multi = bool(state.analysis and state.analysis.is_multi_document)

    if path == "graph":
        return "query_graph"
    if path == "hybrid":
        return ["decompose", "query_graph"] if multi else ["retrieve", "query_graph"]
    return "decompose" if multi else "retrieve"


def _route_after_grade(state: GraphState) -> str:
    """Route based on relevance grading: generate or retry retrieval."""
    if state.is_relevant:
        return "generate"
    if state.retry_count < state.max_retries:
        return "retry_retrieve"
    # Give up and generate with what we have
    return "generate"


def _route_retry_target(state: GraphState) -> list[str] | str:
    """Re-run whichever path(s) were active for this query."""
    path = state.active_path
    if path == "graph":
        return "query_graph"
    if path == "hybrid":
        return ["retrieve", "query_graph"]
    return "retrieve"


def _route_after_hallucination(state: GraphState) -> str:
    """Route based on hallucination check: finish or regenerate."""
    if state.is_grounded:
        return "end"
    if state.retry_count < state.max_retries:
        return "regenerate"
    return "end"


def _increment_retry(state: GraphState) -> dict:
    """Increment the retry counter."""
    return {"retry_count": state.retry_count + 1}


def build_graph() -> StateGraph:
    """Build and compile the RAG LangGraph.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    graph = StateGraph(GraphState)

    # Add nodes
    graph.add_node("analyze_query", analyze_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("decompose", decompose_query)
    graph.add_node("retrieve_multi", retrieve_multi)
    graph.add_node("query_graph", query_graph)
    graph.add_node("rerank", rerank)
    graph.add_node("fetch_related_tables", fetch_related_tables)
    graph.add_node("grade_relevance", grade_relevance)
    graph.add_node("generate", generate)
    graph.add_node("check_hallucination", check_hallucination)
    graph.add_node("increment_retry", _increment_retry)

    # Set entry point
    graph.set_entry_point("analyze_query")

    # Conditional routing after analysis — narrative / graph / hybrid (hybrid
    # fans out to two nodes in the same superstep). The explicit destination
    # list isn't required for runtime dispatch (LangGraph resolves returned
    # node names dynamically) but is needed for correct graph visualization.
    graph.add_conditional_edges(
        "analyze_query",
        _route_after_analysis,
        ["retrieve", "decompose", "query_graph"],
    )

    # Single-company narrative path
    graph.add_edge("retrieve", "rerank")

    # Multi-company narrative path
    graph.add_edge("decompose", "retrieve_multi")
    graph.add_edge("retrieve_multi", "rerank")

    # rerank -> fetch_related_tables resolves table_ids on the post-rerank
    # narrative chunks to full Neo4j Table rows (related_tables), so a table
    # co-located with a retrieved chunk surfaces even on a pure-narrative query.
    graph.add_edge("rerank", "fetch_related_tables")

    # Both the narrative path and the graph path converge at grade_relevance.
    # fetch_related_tables writes related_tables, query_graph writes
    # graph_results — disjoint keys, so this is a safe join even when both ran
    # in the same superstep (hybrid intent). grade_relevance fires once per
    # superstep regardless of how many incoming edges triggered it.
    graph.add_edge("fetch_related_tables", "grade_relevance")
    graph.add_edge("query_graph", "grade_relevance")

    # Conditional after grading
    graph.add_conditional_edges(
        "grade_relevance",
        _route_after_grade,
        {
            "generate": "generate",
            "retry_retrieve": "increment_retry",
        },
    )

    # Retry loops back to whichever path(s) were active
    graph.add_conditional_edges(
        "increment_retry",
        _route_retry_target,
        ["retrieve", "query_graph"],
    )

    # After generation
    graph.add_edge("generate", "check_hallucination")

    # Final routing
    graph.add_conditional_edges(
        "check_hallucination",
        _route_after_hallucination,
        {
            "end": END,
            "regenerate": "generate",
        },
    )

    return graph.compile()


# Singleton compiled graph
rag_graph = build_graph()


def query(question: str, chat_history: list[dict] | None = None) -> dict:
    """Run a query through the RAG pipeline.

    Args:
        question: User's question about 10-K filings.
        chat_history: Optional conversation history for context.

    Returns:
        Dict with 'answer', 'citations', and metadata.
    """
    initial_state = GraphState(
        query=question,
        chat_history=chat_history or [],
    )

    result = rag_graph.invoke(initial_state)

    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "is_grounded": result["is_grounded"],
        "query_type": result["analysis"].query_type if result.get("analysis") else "factual",
    }
