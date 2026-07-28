# 10-K Filing RAG — Annual Report Q&A System

> RAG + graph system for SEC Form 10-K annual reports: hybrid vector search over narrative
> sections and table summaries, a Neo4j company/fiscal-year/table graph for trend and
> cross-company lookups, multi-company corpus support (PDF-only, no XBRL).

## Overview

This system ingests 10-K PDFs page by page, splits them by their fixed Item structure (Business,
Risk Factors, MD&A, Financial Statements, etc.), and answers natural language questions with
cited sources — routing each query to whichever store actually answers it well:

- **Qdrant** holds narrative prose (Item 1 Business, 1A Risk Factors, 3 Legal Proceedings, 7
  MD&A, etc.) plus a short LLM-generated summary chunk for every extracted table, for semantic
  search over both. Every chunk carries `table_ids` for any table stitched onto the same
  page/Item, so a table surfaces whenever a chunk referencing it is retrieved — not only when the
  table's own summary chunk is the hit.
- **Neo4j** holds exactly `Company → FiscalYear → Table` (raw table text, not parsed line items;
  nothing else is persisted) for trend and cross-company comparison queries that vector
  similarity answers poorly.

**Tables are kept as raw text, not parsed into structured line items.** Real 10-K tables are
inconsistently formatted by PDF-to-markdown conversion — a single financial statement is
routinely split into several small disconnected table fragments, sometimes with genuinely
merged/corrupted cells, and some figures appear as plain prose rather than table syntax at all.
A deterministic column-parser turned out to be fragile against this in practice. Instead, tables
are stitched back together per page/Item and handed to the generation LLM to read and compute
from directly — one best-effort LLM call at ingestion time just labels each table's statement
type and writes a short summary, purely as a retrieval hint that's never a hard include/exclude
gate.

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                            INGESTION PIPELINE                             │
├───────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  PDF → LiteParse → Classify 10-K → Chunk page-by-page → Process tables    │
│         (per-page     (+ filing        (prose + raw tables,  (best-effort │
│          markdown)     metadata)       exact page numbers,    type guess  │
│                                         table_ids linking      + summary) │
│                                         co-located chunks)         │       │
│                                              │                    │       │
│                                              ├─ Embed prose + table        │
│                                              │  summaries → Qdrant         │
│                                              └─ Upsert graph (Company →    │
│                                                 FiscalYear → Table)        │
│                                                 → Neo4j                   │
└───────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────────┐
│                        QUERY PIPELINE (LangGraph)                         │
├───────────────────────────────────────────────────────────────────────────┤
│                                                                           │
│  Query → Analyze (intent) → Route ─┬─ narrative → Retrieve/Decompose →   │
│                                     │   Rerank → Fetch related tables     │
│                                     │   (by table_ids on reranked chunks) │
│                                     ├─ quantitative → Query Graph (Cypher │
│                                     │   template, fetches raw tables)     │
│                                     └─ hybrid → both, parallel            │
│                                                                           │
│                              Grade → Generate → Hallucination Check       │
└───────────────────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | openai/gpt-oss-120b via Groq | Generation, classification, grading, table labeling |
| Embeddings | Jina AI Cloud (jina-embeddings-v3) | Dense semantic vectors (1024-dim) over prose + table summaries |
| Sparse Vectors | fastembed BM25 | Keyword matching for financial/legal terminology |
| Reranker | Jina Reranker v3 | Post-retrieval relevance reranking (narrative path only) |
| Vector Store | Qdrant Cloud | Hybrid search with RRF fusion — narrative prose + table summaries |
| Graph Store | Neo4j | Company → FiscalYear → Table graph |
| Parsing | LiteParse | PDF → per-page markdown with table preservation |
| Orchestration | LangGraph | Stateful, intent-routed retrieval flow (narrative/graph/hybrid) |
| UI | Gradio | Upload filings + chat interface |

## Neo4j Schema

Nothing but the company/fiscal-year/table hierarchy is persisted — no entity graph, no
proceeded-by history, no extra node types:

```
(:Company {name, ticker, cik})
(:FiscalYear {filing_id, fiscal_year, period_end, filed_date})
(:Table {table_id, raw_text, page_number, item_number, statement_type_guess, summary})

(Company)-[:HAS_FISCAL_YEAR]->(FiscalYear)-[:HAS_TABLE]->(Table)
```

`ticker` (not `cik`) is the natural key for `Company` identity: CIK is an EDGAR
submission-header field, not reliably present in a PDF's visible body text, whereas the
ticker symbol is required on the cover page's "Title of each class / Trading Symbol / Name
of exchange" table for any Section 12(b) registrant.

There's no `LineItem`/`Concept` layer — a trend or comparison query fetches the relevant raw
`Table` rows for the companies/fiscal years in question and hands them to the generation LLM to
read and compute from, rather than pre-extracting comparable numeric facts at ingestion time.

A `Table`'s `table_id` is also carried (`table_ids`) on every Qdrant chunk stitched onto its same
page/Item — see [Chunk ↔ Table linking](#chunk--table-linking) below — so retrieval can resolve
a chunk hit back to the full raw table without a separate graph query.

## Chunk ↔ Table Linking

Every `DocumentChunk` carries a `table_ids` list: for a prose chunk, the table(s) stitched onto
the same page/Item (chunker.py); for a table's own auto-generated summary chunk, the single table
it summarizes. Both mechanisms feed the same Neo4j lookup at query time
(`GraphSearcher.get_tables_by_id`), so a table surfaces whichever way retrieval finds it —
because its summary chunk matched semantically, or because a nearby prose chunk did.

## Project Structure

```
src/
├── config.py                   # Settings from .env (Groq/Jina/Qdrant/Neo4j)
├── main.py                     # CLI entry point
├── app.py                      # Gradio UI
├── ingestion/
│   ├── parser.py                # LiteParse PDF → per-page markdown + raw text (+ table-count signal)
│   ├── classifier.py            # 10-K classification gate + filing metadata extraction
│   ├── chunker.py                # Page-by-page Item-aware chunking, table extraction/stitching/linking
│   ├── table_processor.py        # Best-effort table statement-type + summary (one LLM call/table)
│   ├── embeddings.py             # Jina dense + BM25 sparse encoding (prose + table summaries)
│   ├── vectorstore.py            # Qdrant CRUD operations
│   ├── graph_store.py            # Neo4j schema init + MERGE-based upserts
│   ├── pipeline.py               # End-to-end ingestion orchestration
│   └── models.py                 # Pydantic data models
├── retrieval/
│   ├── hybrid_search.py          # Qdrant hybrid (dense + sparse + RRF) — prose + table summaries
│   ├── reranker.py               # Jina Reranker v3 client
│   ├── graph_search.py            # Fixed Cypher templates (trend/comparison/table-id lookup)
│   └── entity_resolution.py       # Company name resolution against Neo4j
└── graph/
    ├── state.py                   # LangGraph state schema
    ├── nodes.py                   # Graph node implementations
    └── graph.py                   # Graph definition + compilation (narrative/graph/hybrid routing)
```

## Setup

### Prerequisites

- Python 3.11+
- Node.js >= 18 (required by LiteParse)
- A Neo4j instance — local Docker (`docker-compose.yml` included) or a hosted AuraDB instance
- API keys for Groq, Jina AI, and Qdrant Cloud

### Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/tenk-rag.git
cd tenk-rag

# Install dependencies
pip install -e .

# Start Neo4j locally (skip if using AuraDB — see Environment Variables below)
docker compose up -d neo4j

# Configure environment
cp .env.example .env
# Fill in your API keys and Neo4j credentials in .env
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Groq API key (for gpt-oss-120b) |
| `JINA_API_KEY` | Jina AI API key (embeddings + reranker) |
| `QDRANT_URL` | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | Qdrant collection name (default `tenk_filings`) |
| `NEO4J_URI` | Neo4j connection URI — `bolt://localhost:7687` for local Docker, or `neo4j+s://<db-id>.databases.neo4j.io` for AuraDB |
| `NEO4J_USER` | Neo4j username (`neo4j` for local Docker; AuraDB may issue a different one) |
| `NEO4J_PASSWORD` | Neo4j password (must match `docker-compose.yml` for local, or your Aura instance) |
| `NEO4J_DATABASE` | Neo4j database name — `neo4j` for local Docker; **AuraDB instances often name the default database after the instance ID, not `neo4j`** — check `SHOW DATABASES` against the `system` database if `create_constraints()` fails with `DatabaseNotFound` |

## Usage

### CLI

```bash
# Ingest a 10-K PDF filing
python -m src.main ingest path/to/company_10k.pdf

# Ask questions
python -m src.main ask "What risk factors does the company disclose?"
python -m src.main ask "How did net income change from 2023 to 2025?"
```

### Gradio UI

```bash
python -m src.app
# Opens at http://localhost:7860
```

## Design Decisions

1. **Tables are kept as raw text, never parsed into structured line items** — real filings
   fragment one logical financial statement across several disconnected table blocks (sometimes
   with a years/columns header table entirely separate from the line-item rows), inconsistent
   column counts, and even plain-prose figures with no table syntax at all. A deterministic
   column-aligning parser was tried and broke against this; an LLM reading the raw (page/Item-
   stitched) table text at query time is more robust than trying to perfectly reconstruct row/
   column alignment at ingestion time.

2. **Page-by-page chunking, not whole-document** — LiteParse's per-page `markdown` (not the
   whole-document `full_text`, which doesn't cleanly decompose back into pages) is processed
   independently per page with "current Item" state carried across page boundaries, so every
   chunk and table gets an exact page number for citation and same-page/Item table stitching.

3. **Item-heading detection matches both markdown headings and bold text** — real filings render
   Item headings inconsistently (some as `#`/`##`/`###`, some as `**Item N. Title**` bold plain
   text) depending on how the source PDF's font weight was interpreted during conversion; relying
   on only one format silently merged whole Items (including Item 8's financial statements) into
   the wrong section.

4. **Best-effort table labeling, never a hard gate** — one LLM call per stitched table assigns a
   `statement_type_guess` and a short summary, used only as a retrieval/filtering hint. Nothing is
   ever discarded because of it — an earlier design that hard-filtered tables by a title-matching
   classifier silently dropped an entire filing's financial data when the classifier missed the
   section title.

5. **Fixed Cypher templates over LLM-generated Cypher** — the graph schema is small and fixed,
   and two templates (trend, comparison) cover every confirmed query pattern. Free-form
   LLM-generated Cypher against a live graph risks hallucinated relationship names and unbounded
   traversals with no easy guardrail.

6. **`ticker` as the Company natural key, not `cik`** — CIK is an EDGAR submission-header field,
   not reliably present in a PDF's visible body text; the ticker symbol is.

7. **Neo4j holds only Company → FiscalYear → Table, nothing else** — an earlier design also
   persisted Segment/Subsidiary/Person/Firm nodes from best-effort entity extraction. Deliberately
   dropped: it added an ingestion LLM-extraction step and a whole query-intent branch for a fact
   type (auditor/subsidiary/segment/officer) that's out of scope for what the graph is meant to
   answer — trend and cross-company table lookups.

8. **`table_ids` link every chunk to its co-located table** — a prose chunk carries the
   `table_id`(s) stitched onto the same page/Item, not just a table's own summary chunk. Without
   this, a table sitting on a page whose surrounding narrative gets retrieved (but whose own
   summary chunk doesn't rank highly) would never reach the answer.

9. **LiteParse's own table-detection signal as a miss-detector, not a guess** — LiteParse's
   layout pass already detects both ruled and borderless ("text table run") tables before
   rendering markdown; `ParsedPage.complexity.layout` exposes per-page counts for both. chunker.py
   compares its own captured pipe-block count against this ground truth and logs a warning when
   it captured fewer — surfacing a possible missed table instead of losing it silently.

10. **Hybrid search over dense-only (narrative path)** — 10-K narrative text has specific
    terminology where keyword matching outperforms pure semantic search. RRF fusion gives the
    best of both.

11. **LangGraph over a linear chain** — Conditional routing by query intent (narrative/graph/
    hybrid, with hybrid fanning out to both retrieval paths in parallel), retry logic, and
    hallucination checking require stateful orchestration that a linear chain can't handle.
