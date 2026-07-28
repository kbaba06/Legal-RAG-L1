"""Hybrid search combining Jina dense vectors + BM25 sparse vectors via Qdrant."""

from qdrant_client import QdrantClient, models

from src.config import settings
from src.ingestion.embeddings import JinaEmbeddings, SparseEncoder
from src.ingestion.vectorstore import get_qdrant_client


class HybridSearcher:
    """Performs hybrid (dense + sparse) search over narrative 10-K prose, with
    optional company/fiscal-year/Item metadata filtering."""

    def __init__(self):
        self.client: QdrantClient = get_qdrant_client()
        self.collection_name = settings.qdrant_collection_name
        self.jina = JinaEmbeddings()
        self.sparse_encoder = SparseEncoder()

    def search(
        self,
        query: str,
        top_k: int | None = None,
        company_filter: list[str] | None = None,
        fiscal_year_filter: list[int] | None = None,
        item_filter: list[str] | None = None,
    ) -> list[dict]:
        """Execute hybrid search combining dense and sparse retrieval.

        Uses Qdrant's prefetch + fusion to combine results from both
        dense (semantic) and sparse (keyword) searches via RRF.

        Args:
            query: Search query text.
            top_k: Number of results to return.
            company_filter: Optional list of company names to restrict search.
            fiscal_year_filter: Optional list of fiscal years to restrict search.
            item_filter: Optional list of 10-K Item numbers to restrict search.

        Returns:
            List of result dicts with content, metadata, and score.
        """
        top_k = top_k or settings.retrieval_top_k

        # Encode query for both dense and sparse
        dense_vector = self.jina.embed_query(query)
        sparse_indices, sparse_values = self.sparse_encoder.encode_query(query)

        # Build filter conditions
        must_conditions = []
        if company_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="company_name",
                    match=models.MatchAny(any=company_filter),
                )
            )
        if fiscal_year_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="fiscal_year",
                    match=models.MatchAny(any=fiscal_year_filter),
                )
            )
        if item_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="item_number",
                    match=models.MatchAny(any=item_filter),
                )
            )

        query_filter = models.Filter(must=must_conditions) if must_conditions else None

        # Hybrid search using prefetch + RRF fusion
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    limit=top_k * 2,
                    filter=query_filter,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                    using="sparse",
                    limit=top_k * 2,
                    filter=query_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
        )

        # Format results
        formatted = []
        for point in results.points:
            formatted.append(
                {
                    "id": point.id,
                    "score": point.score,
                    "content": point.payload.get("content", ""),
                    "document_id": point.payload.get("document_id", ""),
                    "document_name": point.payload.get("document_name", ""),
                    "ticker": point.payload.get("ticker", ""),
                    "fiscal_year": point.payload.get("fiscal_year", 0),
                    "chunk_type": point.payload.get("chunk_type", ""),
                    "section_title": point.payload.get("section_title", ""),
                    "item_number": point.payload.get("item_number", ""),
                    "page_number": point.payload.get("page_number", 0),
                    "parent_chunk_id": point.payload.get("parent_chunk_id"),
                    "chunk_id": point.payload.get("chunk_id", ""),
                    "table_ids": point.payload.get("table_ids", []),
                }
            )

        return formatted

    def close(self):
        self.jina.close()
