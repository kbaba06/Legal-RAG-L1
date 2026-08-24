# 10-K Filing RAG — Annual Report Q&A System

RAG system for SEC Form 10-K annual reports. Upload a 10-K PDF and ask questions about it —
business narrative, risk factors, and financial trends/comparisons across companies and fiscal
years.

- **Qdrant** holds narrative prose and a summary chunk for every extracted table, for hybrid
  (dense + sparse) semantic search.
- **Neo4j** holds `Company → FiscalYear → Table` (raw table text, not parsed line items) for
  trend and cross-company comparison queries.
- **LangGraph** routes each query to whichever store answers it best — narrative, graph, or both.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | openai/gpt-oss-120b via Groq |
| Embeddings | Jina AI Cloud (jina-embeddings-v3) |
| Sparse Vectors | fastembed BM25 |
| Reranker | Jina Reranker v3 |
| Vector Store | Qdrant Cloud |
| Graph Store | Neo4j |
| Parsing | LiteParse |
| Orchestration | LangGraph |
| UI | Gradio |

## Setup

### Prerequisites

- Python 3.11+
- Node.js >= 18 (required by LiteParse)
- A Neo4j AuraDB instance
- API keys for Groq, Jina AI, and Qdrant Cloud

### Installation

```bash
git clone https://github.com/<your-username>/tenk-rag.git
cd tenk-rag

pip install -e .

cp .env.example .env
# Fill in your API keys and AuraDB credentials in .env
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | Groq API key (for gpt-oss-120b) |
| `JINA_API_KEY` | Jina AI API key (embeddings + reranker) |
| `QDRANT_URL` | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | Qdrant collection name (default `tenk_filings`) |
| `NEO4J_URI` | AuraDB connection URI — `neo4j+s://<db-id>.databases.neo4j.io` |
| `NEO4J_USER` | AuraDB instance username |
| `NEO4J_PASSWORD` | AuraDB instance password |
| `NEO4J_DATABASE` | AuraDB often names the default database after the instance ID, not `neo4j` |

## Usage

### CLI

```bash
# Ingest a 10-K PDF filing
python -m src.main ingest path/to/company_10k.pdf

# Ask questions
python -m src.main ask "What risk factors does the company disclose?"
python -m src.main ask "How did net income change from 2023 to 2025?"
```

Re-ingesting a filing already in the system (same ticker + fiscal year) is rejected with a clear
error rather than silently re-running or duplicating data.

### Gradio UI

```bash
python -m src.app
# Opens at http://localhost:7860
```

## Neo4j Schema

```
(:Company {name, ticker, cik})
(:FiscalYear {filing_id, fiscal_year, period_end, filed_date})
(:Table {table_id, raw_text, page_number, item_number, statement_type_guess, summary})

(Company)-[:HAS_FISCAL_YEAR]->(FiscalYear)-[:HAS_TABLE]->(Table)
```

Nothing else is persisted. A `Table`'s `table_id` is also carried (`table_ids`) on every Qdrant
chunk stitched onto its same page/Item, so retrieval can resolve a chunk hit back to the full raw
table without a separate graph query.
