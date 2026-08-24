"""Neo4j graph store operations for the 10-K company/fiscal-year/table graph.

Schema: (Company)-[:HAS_FISCAL_YEAR]->(FiscalYear)-[:HAS_TABLE]->(Table).
Nothing else is stored — tables are the only fact persisted per fiscal year.
Tables are stored as raw text with a best-effort statement-type label —
there's no LineItem/Concept layer; the query-time LLM reads the raw table
text directly (see table_processor.py's docstring for why).
"""

from neo4j import Driver, GraphDatabase

from src.config import settings
from src.ingestion.models import ExtractedTable, FilingMetadata


def get_neo4j_driver() -> Driver:
    """Create and return a Neo4j driver connected to the configured instance."""
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )


def create_constraints(driver: Driver | None = None) -> None:
    """Create uniqueness constraints for idempotent MERGE-based upserts.

    Safe to call repeatedly — uses IF NOT EXISTS so re-running on an already
    initialized database is a no-op.
    """
    owns_driver = driver is None
    if driver is None:
        driver = get_neo4j_driver()

    constraints = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Company) REQUIRE c.ticker IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (f:FiscalYear) REQUIRE f.filing_id IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Table) REQUIRE t.table_id IS UNIQUE",
    ]

    try:
        with driver.session(database=settings.neo4j_database) as session:
            for statement in constraints:
                session.run(statement)
    finally:
        if owns_driver:
            driver.close()


def filing_exists(filing_id: str, driver: Driver | None = None) -> bool:
    """Check whether a FiscalYear node with this filing_id already exists —
    used to reject re-ingesting the same filing before doing any of the
    expensive chunking/table-processing/embedding work."""
    owns_driver = driver is None
    if driver is None:
        driver = get_neo4j_driver()

    try:
        with driver.session(database=settings.neo4j_database) as session:
            result = session.run(
                "MATCH (f:FiscalYear {filing_id: $filing_id}) RETURN f LIMIT 1",
                filing_id=filing_id,
            )
            return result.peek() is not None
    finally:
        if owns_driver:
            driver.close()


def _upsert_company_and_fiscal_year(tx, filing: FilingMetadata):
    tx.run(
        """
        MERGE (c:Company {ticker: $ticker})
        ON CREATE SET c.name = $company_name, c.cik = $cik
        ON MATCH SET c.name = $company_name
        MERGE (f:FiscalYear {filing_id: $filing_id})
        SET f.fiscal_year = $fiscal_year, f.period_end = $period_end, f.filed_date = $filed_date
        MERGE (c)-[:HAS_FISCAL_YEAR]->(f)
        """,
        ticker=filing.ticker,
        company_name=filing.company_name,
        cik=filing.cik,
        filing_id=filing.filing_id,
        fiscal_year=filing.fiscal_year,
        period_end=filing.period_end,
        filed_date=filing.filed_date,
    )


def _upsert_table(tx, filing: FilingMetadata, table: ExtractedTable):
    tx.run(
        """
        MATCH (f:FiscalYear {filing_id: $filing_id})
        MERGE (t:Table {table_id: $table_id})
        SET t.raw_text = $raw_text, t.page_number = $page_number,
            t.item_number = $item_number, t.statement_type_guess = $statement_type_guess,
            t.summary = $summary
        MERGE (f)-[:HAS_TABLE]->(t)
        """,
        filing_id=filing.filing_id,
        table_id=table.table_id,
        raw_text=table.raw_text,
        page_number=table.page_number,
        item_number=table.item_number,
        statement_type_guess=table.statement_type_guess,
        summary=table.summary,
    )


def upsert_filing_graph(
    filing: FilingMetadata,
    tables: list[ExtractedTable],
    driver: Driver | None = None,
) -> dict:
    """Idempotent MERGE-based upsert of one filing's graph data: Company,
    FiscalYear, and its Tables — nothing else."""
    owns_driver = driver is None
    if driver is None:
        driver = get_neo4j_driver()

    stats = {"tables_upserted": 0}

    try:
        with driver.session(database=settings.neo4j_database) as session:
            session.execute_write(_upsert_company_and_fiscal_year, filing)

            for table in tables:
                session.execute_write(_upsert_table, filing, table)
                stats["tables_upserted"] += 1
    finally:
        if owns_driver:
            driver.close()

    return stats
