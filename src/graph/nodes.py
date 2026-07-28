"""LangGraph node implementations for the RAG pipeline."""

import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import settings
from src.graph.state import Citation, GraphState, QueryAnalysis
from src.ingestion.chunker import ITEM_TITLES
from src.retrieval.entity_resolution import resolve_company_names
from src.retrieval.graph_search import GraphSearcher, guess_statement_type
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import JinaReranker

_ITEM_LIST_TEXT = "\n".join(f"- {num}: {title}" for num, title in ITEM_TITLES.items())


# ------------------------------------------------------------------
# LLM setup
# ------------------------------------------------------------------

def _get_llm(temperature: float = 0.0, max_tokens: int = 1024) -> ChatGroq:
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


# ------------------------------------------------------------------
# Node: Query Analyzer
# ------------------------------------------------------------------

QUERY_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", f"""You are a 10-K filing query analyzer. Given a user query about 10-K annual
reports, analyze it and respond with a JSON object containing:
- "is_multi_document": true if the query compares or references multiple companies
  or fiscal years
- "query_intent": one of:
  - "narrative": asks about business description, risk factors, legal proceedings,
    or MD&A discussion (prose)
  - "quantitative": asks about specific financial metrics, comparisons, or trends over time
  - "hybrid": asks about both
- "target_companies": list of company names mentioned (empty if general query)
- "target_fiscal_years": list of fiscal years mentioned, as 4-digit strings,
  e.g. ["2023", "2024"]
- "target_items": list of relevant 10-K Item numbers, from this set:
{_ITEM_LIST_TEXT}
- "target_concepts": free-text financial metrics/concepts mentioned (e.g. "net income",
  "R&D expense", "gross margin") — used only as a retrieval hint, not a controlled vocabulary
- "query_variants": 2-3 reformulations of the query for better retrieval
- "query_type": one of "factual", "comparative", "procedural", "definitional"

Respond ONLY with valid JSON, no other text."""),
    ("human", "{query}"),
])


def analyze_query(state: GraphState) -> dict:
    """Analyze the user query to determine retrieval strategy (narrative vs. graph vs. both)."""
    llm = _get_llm(max_tokens=768)
    chain = QUERY_ANALYSIS_PROMPT | llm

    response = chain.invoke({"query": state.query})

    try:
        analysis_data = json.loads(response.content)
    except json.JSONDecodeError:
        # Fallback to defaults if LLM output is malformed
        analysis_data = {}

    query_intent = analysis_data.get("query_intent", "narrative")
    if query_intent not in {"narrative", "quantitative", "hybrid"}:
        query_intent = "narrative"

    analysis = QueryAnalysis(
        original_query=state.query,
        is_multi_document=analysis_data.get("is_multi_document", False),
        query_intent=query_intent,
        target_companies=analysis_data.get("target_companies", []),
        target_fiscal_years=[str(y) for y in analysis_data.get("target_fiscal_years", [])],
        target_items=[str(i).lower() for i in analysis_data.get("target_items", [])],
        target_concepts=analysis_data.get("target_concepts", []),
        query_variants=analysis_data.get("query_variants", [state.query]),
        query_type=analysis_data.get("query_type", "factual"),
    )

    # active_path drives conditional routing in graph.py — set here since
    # LangGraph's conditional-edge functions read state but can't write it.
    active_path = {"quantitative": "graph", "hybrid": "hybrid"}.get(query_intent, "narrative")

    return {"analysis": analysis, "active_path": active_path}


# ------------------------------------------------------------------
# Node: Retrieve (single-company narrative path)
# ------------------------------------------------------------------

def retrieve(state: GraphState) -> dict:
    """Retrieve relevant narrative chunks using hybrid search."""
    searcher = HybridSearcher()
    analysis = state.analysis

    all_results = []
    queries = [state.query] + (analysis.query_variants if analysis else [])

    company_filter = None
    fiscal_year_filter = None
    item_filter = None
    if analysis:
        if analysis.target_companies:
            company_filter = resolve_company_names(analysis.target_companies) or None
        if analysis.target_fiscal_years:
            fiscal_year_filter = [
                int(y) for y in analysis.target_fiscal_years if y.isdigit()
            ] or None
        if analysis.target_items:
            item_filter = analysis.target_items or None

    for query in queries:
        results = searcher.search(
            query=query,
            top_k=settings.retrieval_top_k,
            company_filter=company_filter,
            fiscal_year_filter=fiscal_year_filter,
            item_filter=item_filter,
        )
        all_results.extend(results)

    # Deduplicate by chunk_id
    seen = set()
    unique_results = []
    for r in all_results:
        cid = r.get("chunk_id", r.get("id"))
        if cid not in seen:
            seen.add(cid)
            unique_results.append(r)

    searcher.close()
    return {"retrieved_docs": unique_results}


# ------------------------------------------------------------------
# Node: Decompose (multi-company path)
# ------------------------------------------------------------------

DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a 10-K query decomposer. The user wants to compare information across
multiple companies' (or fiscal years') filings. Break the query into sub-queries, one per company.

Respond with a JSON array where each element has:
- "query": the sub-query to run against that company's filing(s)
- "company": which company to search (as mentioned in the original query)

Respond ONLY with valid JSON array."""),
    ("human", "Original query: {query}\nTarget companies: {companies}"),
])


def decompose_query(state: GraphState) -> dict:
    """Decompose a multi-company query into per-company sub-queries."""
    llm = _get_llm(max_tokens=512)
    chain = DECOMPOSE_PROMPT | llm

    analysis = state.analysis
    companies = analysis.target_companies if analysis else []

    response = chain.invoke({
        "query": state.query,
        "companies": ", ".join(companies),
    })

    try:
        sub_queries = json.loads(response.content)
    except json.JSONDecodeError:
        # Fallback: same query for each company
        sub_queries = [{"query": state.query, "company": company} for company in companies]

    return {"sub_queries": sub_queries}


# ------------------------------------------------------------------
# Node: Retrieve per sub-query (multi-company path)
# ------------------------------------------------------------------

def retrieve_multi(state: GraphState) -> dict:
    """Execute retrieval for each sub-query with company-specific filtering."""
    searcher = HybridSearcher()
    sub_results = []

    for sq in state.sub_queries:
        query = sq.get("query", state.query)
        company_mention = sq.get("company", "")

        resolved = resolve_company_names([company_mention]) if company_mention else []
        results = searcher.search(
            query=query,
            top_k=settings.retrieval_top_k,
            company_filter=resolved or None,
        )
        sub_results.append(results)

    searcher.close()

    # Flatten for reranking
    all_docs = []
    for results in sub_results:
        all_docs.extend(results)

    return {"retrieved_docs": all_docs, "sub_results": sub_results}


# ------------------------------------------------------------------
# Node: Query graph (quantitative path)
# ------------------------------------------------------------------

def _select_graph_template(companies: list[str]) -> str:
    return "comparison" if len(companies) > 1 else "trend"


def query_graph(state: GraphState) -> dict:
    """Query Neo4j for raw financial tables using a fixed Cypher template
    selected by query intent — see graph_search.py for why templates rather
    than LLM-generated Cypher, and why raw tables rather than pre-extracted
    line items."""
    analysis = state.analysis
    if not analysis:
        return {"graph_results": []}

    companies = resolve_company_names(analysis.target_companies)
    if not companies:
        return {"graph_results": []}

    template = _select_graph_template(companies)
    statement_type = guess_statement_type(analysis.target_concepts)

    searcher = GraphSearcher()
    try:
        if template == "comparison":
            if not analysis.target_fiscal_years:
                return {"graph_results": []}
            results = searcher.search(
                "comparison",
                companies=companies,
                fiscal_year=analysis.target_fiscal_years[0],
                statement_type=statement_type,
            )
        else:  # trend
            results = searcher.search(
                "trend",
                company=companies[0],
                fiscal_years=analysis.target_fiscal_years or None,
                statement_type=statement_type,
            )
    finally:
        searcher.close()

    return {"graph_results": results}


# ------------------------------------------------------------------
# Node: Rerank
# ------------------------------------------------------------------

def rerank(state: GraphState) -> dict:
    """Rerank retrieved narrative documents using Jina Reranker v3.

    Only applies to retrieved_docs (free text) — graph_results are structured
    rows, not something a text reranker scores meaningfully.
    """
    if not state.retrieved_docs:
        return {"reranked_docs": []}

    reranker = JinaReranker()
    reranked = reranker.rerank(
        query=state.query,
        documents=state.retrieved_docs,
        top_n=settings.rerank_top_n,
    )
    reranker.close()

    return {"reranked_docs": reranked}


# ------------------------------------------------------------------
# Node: Fetch tables related to reranked narrative chunks
# ------------------------------------------------------------------

def fetch_related_tables(state: GraphState) -> dict:
    """Resolve the table_ids carried on post-rerank narrative chunks (see
    chunker.py's page/item co-location linking and models.py's DocumentChunk
    docstring) to their full Table rows in Neo4j, so a table sitting on the
    same page as a retrieved chunk gets pulled into the answer even when the
    query never routed through query_graph."""
    table_ids = sorted({tid for doc in state.reranked_docs for tid in doc.get("table_ids", [])})
    if not table_ids:
        return {"related_tables": []}

    searcher = GraphSearcher()
    try:
        rows = searcher.get_tables_by_id(table_ids)
    finally:
        searcher.close()

    return {"related_tables": rows}


# ------------------------------------------------------------------
# Node: Grade relevance
# ------------------------------------------------------------------

GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a relevance grader for 10-K filing retrieval.
Given a query and retrieved content (narrative excerpts and/or structured financial data),
determine if the content can answer the query.

Respond with ONLY "yes" or "no"."""),
    ("human", """Query: {query}

Retrieved content:
{content}

Does this content contain relevant information to answer the query?"""),
])


def _all_table_rows(state: GraphState) -> list[dict]:
    """Combine query_graph's direct answer (graph_results) with tables pulled
    in via co-located narrative chunks (related_tables), deduped by table_id
    since the same table can surface through both paths on a hybrid query."""
    seen = set()
    combined = []
    for row in state.graph_results + state.related_tables:
        table_id = row.get("table_id")
        if table_id in seen:
            continue
        seen.add(table_id)
        combined.append(row)
    return combined


def _format_graph_results_as_context(rows: list[dict]) -> str:
    """Format Neo4j Table rows for inclusion in the LLM context — one labeled
    block per raw table. There's no pre-extracted value to put in a table
    cell; the LLM reads the raw table text itself to find/compute the answer
    (see graph_search.py's docstring for why).
    """
    if not rows:
        return ""

    blocks = []
    for row in rows:
        label = (
            f"[{row.get('company', '')} FY{row.get('fiscal_year', '')} — "
            f"{row.get('statement_type_guess') or 'Table'}, page {row.get('page_number', '')}]"
        )
        blocks.append(f"{label}\n{row.get('raw_text', '')}")
    return "\n\n".join(blocks)


def grade_relevance(state: GraphState) -> dict:
    """Check if retrieved narrative chunks and/or graph facts are relevant to the query."""
    table_rows = _all_table_rows(state)
    if not state.reranked_docs and not table_rows:
        return {"is_relevant": False}

    llm = _get_llm(max_tokens=1024)
    chain = GRADE_PROMPT | llm

    content_parts = [doc["content"] for doc in state.reranked_docs[:5]]
    if table_rows:
        content_parts.append(_format_graph_results_as_context(table_rows))
    content = "\n\n---\n\n".join(content_parts)

    response = chain.invoke({"query": state.query, "content": content})
    is_relevant = "yes" in response.content.lower()

    return {"is_relevant": is_relevant}


# ------------------------------------------------------------------
# Node: Generate answer
# ------------------------------------------------------------------

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a 10-K filing analysis assistant. Answer the user's question
based ONLY on the provided context, which may include narrative excerpts and/or
structured financial data tables.

Rules:
- Only use information from the provided context
- Cite your sources by referencing company name and section/concept
- If the context contains structured financial data, present numbers precisely, including units
- If you cannot answer from the context, say so clearly
- Be precise and specific — financial figures matter
- For comparative or trend questions, structure your answer to clearly show
  differences over time or across companies"""),
    ("human", """Question: {query}

Context:
{context}

Provide a detailed answer with citations:"""),
])


def generate(state: GraphState) -> dict:
    """Generate the final answer from reranked narrative context and/or graph facts."""
    llm = _get_llm(temperature=0.1, max_tokens=2048)
    chain = GENERATE_PROMPT | llm

    context_parts = []
    citations = []

    for i, doc in enumerate(state.reranked_docs):
        source_label = f"[Source {i + 1}: {doc['document_name']} - {doc['section_title']}]"
        context_parts.append(f"{source_label}\n{doc['content']}")

        citations.append(Citation(
            document_name=doc["document_name"],
            section_title=doc["section_title"],
            item_number=doc.get("item_number", ""),
            page_number=doc.get("page_number", 0),
            chunk_type=doc.get("chunk_type", "prose"),
            content_preview=doc["content"][:200],
        ))

    table_rows = _all_table_rows(state)
    if table_rows:
        table_context = _format_graph_results_as_context(table_rows)
        context_parts.append(f"[Structured Financial Data]\n{table_context}")

        for row in table_rows:
            citations.append(Citation(
                document_name=row.get("company", ""),
                section_title=(
                    f"{row.get('statement_type_guess') or 'Table'} "
                    f"(FY{row.get('fiscal_year', '')}, p.{row.get('page_number', '')})"
                ),
                item_number=row.get("item_number", ""),
                page_number=row.get("page_number", 0) or 0,
                chunk_type="graph_fact",
                content_preview=(row.get("summary") or row.get("raw_text", ""))[:200],
            ))

    context = "\n\n".join(context_parts)
    response = chain.invoke({"query": state.query, "context": context})

    return {"answer": response.content, "citations": citations}


# ------------------------------------------------------------------
# Node: Hallucination check
# ------------------------------------------------------------------

HALLUCINATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a fact-checker for 10-K filing answers.
Given the source context (narrative excerpts and/or structured financial data) and a
generated answer, determine if the answer is fully grounded in the provided context.

Respond with ONLY "grounded" or "not_grounded"."""),
    ("human", """Context:
{context}

Answer:
{answer}

Is this answer fully supported by the context?"""),
])


def check_hallucination(state: GraphState) -> dict:
    """Verify the generated answer is grounded in retrieved narrative context and/or graph facts."""
    table_rows = _all_table_rows(state)
    if not state.answer or (not state.reranked_docs and not table_rows):
        return {"is_grounded": False}

    llm = _get_llm(max_tokens=1024)
    chain = HALLUCINATION_PROMPT | llm

    content_parts = [doc["content"] for doc in state.reranked_docs[:5]]
    if table_rows:
        content_parts.append(_format_graph_results_as_context(table_rows))
    context = "\n\n".join(content_parts)

    response = chain.invoke({"context": context, "answer": state.answer})

    content_lower = response.content.lower()
    is_grounded = "grounded" in content_lower and "not_grounded" not in content_lower

    return {"is_grounded": is_grounded}
