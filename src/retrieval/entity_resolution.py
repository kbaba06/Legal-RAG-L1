"""Company name resolution for query-time filtering.

Neo4j's Company.name is the authoritative company identity (replacing the old
flat Qdrant document_name matching from the legal-doc pipeline).
"""

import difflib

from neo4j import Driver

from src.config import settings
from src.ingestion.graph_store import get_neo4j_driver

_FUZZY_MATCH_THRESHOLD = 0.6


def list_company_names(driver: Driver | None = None) -> list[str]:
    """Return the distinct Company.name values currently stored in Neo4j."""
    owns_driver = driver is None
    if driver is None:
        driver = get_neo4j_driver()

    try:
        with driver.session(database=settings.neo4j_database) as session:
            result = session.run("MATCH (c:Company) RETURN DISTINCT c.name AS name")
            return sorted({record["name"] for record in result if record["name"]})
    finally:
        if owns_driver:
            driver.close()


def _fuzzy_resolve(mention: str, known_names: list[str]) -> str | None:
    """Substring match first (cheap, exact-ish), then fuzzy ratio fallback."""
    mention_lower = mention.lower()
    for name in known_names:
        name_lower = name.lower()
        if mention_lower in name_lower or name_lower in mention_lower:
            return name

    best_match, best_ratio = None, 0.0
    for name in known_names:
        ratio = difflib.SequenceMatcher(None, mention_lower, name.lower()).ratio()
        if ratio > best_ratio:
            best_ratio, best_match = ratio, name

    return best_match if best_ratio >= _FUZZY_MATCH_THRESHOLD else None


def resolve_company_names(mentions: list[str], driver: Driver | None = None) -> list[str]:
    """Map free-text company mentions (e.g. from an LLM) to actual Company.name
    values stored in Neo4j. Mentions that don't match anything are dropped
    rather than passed through, since filtering on a nonexistent company would
    silently return zero results.
    """
    if not mentions:
        return []

    known_names = list_company_names(driver)
    resolved = set()
    for mention in mentions:
        match = _fuzzy_resolve(mention, known_names)
        if match:
            resolved.add(match)

    return sorted(resolved)
