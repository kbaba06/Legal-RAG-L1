"""Qdrant Cloud vector store operations with hybrid search support."""

from qdrant_client import QdrantClient, models

from src.config import settings
from src.ingestion.models import EmbeddedChunk


def get_qdrant_client() -> QdrantClient:
    """Create and return a Qdrant client connected to cloud."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )


def create_collection(client: QdrantClient | None = None) -> None:
    """Create the Qdrant collection with dense + sparse vector configuration.

    Sets up:
    - Dense vector: Jina embeddings (1024-dim, cosine similarity)
    - Sparse vector: BM25 for keyword matching
    - Payload indexes for metadata filtering
    """
    if client is None:
        client = get_qdrant_client()

    collection_name = settings.qdrant_collection_name

    # Check if collection already exists
    collections = client.get_collections().collections
    if any(c.name == collection_name for c in collections):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=1024,  # Jina embeddings v3 dimension
                distance=models.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            ),
        },
    )

    # Create payload indexes for efficient filtering.
    client.create_payload_index(
        collection_name=collection_name,
        field_name="document_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="chunk_type",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="company_name",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="ticker",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="fiscal_year",
        field_schema=models.PayloadSchemaType.INTEGER,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="item_number",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=collection_name,
        field_name="section_title",
        field_schema=models.PayloadSchemaType.TEXT,
    )


def upsert_chunks(
    embedded_chunks: list[EmbeddedChunk],
    client: QdrantClient | None = None,
    batch_size: int = 100,
) -> int:
    """Upsert embedded chunks into Qdrant with dense + sparse vectors.

    Args:
        embedded_chunks: Chunks with computed vectors.
        client: Optional Qdrant client (creates new one if None).
        batch_size: Number of points per upsert batch.

    Returns:
        Number of points upserted.
    """
    if client is None:
        client = get_qdrant_client()

    collection_name = settings.qdrant_collection_name
    total_upserted = 0

    for i in range(0, len(embedded_chunks), batch_size):
        batch = embedded_chunks[i : i + batch_size]
        points = []

        for idx, ec in enumerate(batch):
            point_id = abs(hash(ec.chunk.chunk_id)) % (2**63)

            payload = {
                "chunk_id": ec.chunk.chunk_id,
                "document_id": ec.chunk.document_id,
                "document_name": ec.chunk.document_name,
                "company_name": ec.chunk.document_name,
                "ticker": ec.chunk.ticker,
                "fiscal_year": ec.chunk.fiscal_year,
                "content": ec.chunk.content,
                "chunk_type": ec.chunk.chunk_type.value,
                "section_title": ec.chunk.section_title,
                "item_number": ec.chunk.item_number,
                "page_number": ec.chunk.page_number,
                "parent_chunk_id": ec.chunk.parent_chunk_id,
                "table_ids": ec.chunk.table_ids,
                "metadata": ec.chunk.metadata,
            }

            vectors = {"dense": ec.dense_vector}

            # Only add sparse vector if non-empty
            if ec.sparse_indices:
                vectors["sparse"] = models.SparseVector(
                    indices=ec.sparse_indices,
                    values=ec.sparse_values,
                )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=payload,
                )
            )

        client.upsert(
            collection_name=collection_name,
            points=points,
        )
        total_upserted += len(points)

    return total_upserted


def list_document_names(client: QdrantClient | None = None) -> list[str]:
    """Return the distinct document_name values currently stored in the collection."""
    if client is None:
        client = get_qdrant_client()

    names = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=settings.qdrant_collection_name,
            with_payload=["document_name"],
            with_vectors=False,
            limit=256,
            offset=offset,
        )
        for point in points:
            name = point.payload.get("document_name")
            if name:
                names.add(name)
        if offset is None:
            break

    return sorted(names)


def delete_document(document_id: str, client: QdrantClient | None = None) -> None:
    """Delete all chunks belonging to a document.

    Args:
        document_id: The document identifier to remove.
        client: Optional Qdrant client.
    """
    if client is None:
        client = get_qdrant_client()

    client.delete(
        collection_name=settings.qdrant_collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )
        ),
    )
