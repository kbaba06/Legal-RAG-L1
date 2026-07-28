"""Jina AI Cloud embeddings and sparse vector generation."""

import httpx

from src.config import settings
from src.ingestion.models import DocumentChunk, EmbeddedChunk


class JinaEmbeddings:
    """Jina AI Cloud embedding client with task-specific encoding."""

    def __init__(self):
        self.api_key = settings.jina_api_key
        self.model = settings.jina_embedding_model
        self.url = settings.jina_embedding_url
        self._client = httpx.Client(timeout=60.0)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (passage task).

        Args:
            texts: List of text strings to embed.

        Returns:
            List of dense embedding vectors.
        """
        return self._embed(texts, task="retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        """Embed a query string (query task).

        Args:
            text: Query text to embed.

        Returns:
            Dense embedding vector.
        """
        result = self._embed([text], task="retrieval.query")
        return result[0]

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        """Call Jina embedding API.

        Args:
            texts: Texts to embed.
            task: Task type for Jina v3 (retrieval.query or retrieval.passage).

        Returns:
            List of embedding vectors.
        """
        response = self._client.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "input": texts,
                "task": task,
            },
        )
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data["data"]]

    def close(self):
        self._client.close()


class SparseEncoder:
    """BM25-style sparse vector encoder using fastembed.

    Uses Qdrant's fastembed library for local sparse embedding
    generation compatible with Qdrant's sparse vector support.
    """

    def __init__(self):
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name="Qdrant/bm25")

    def encode(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        """Generate sparse vectors for texts.

        Args:
            texts: List of text strings.

        Returns:
            List of (indices, values) tuples for sparse vectors.
        """
        results = []
        embeddings = list(self._model.embed(texts))
        for embedding in embeddings:
            results.append(
                (embedding.indices.tolist(), embedding.values.tolist())
            )
        return results

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """Generate sparse vector for a single query.

        Args:
            text: Query text.

        Returns:
            Tuple of (indices, values) for the sparse vector.
        """
        return self.encode([text])[0]


def embed_chunks(
    chunks: list[DocumentChunk],
    batch_size: int = 32,
) -> list[EmbeddedChunk]:
    """Embed a list of chunks with both dense (Jina) and sparse (BM25) vectors.

    Args:
        chunks: Document chunks to embed.
        batch_size: Number of chunks to embed per API call.

    Returns:
        List of EmbeddedChunks with vectors attached.
    """
    jina = JinaEmbeddings()
    sparse_encoder = SparseEncoder()
    embedded_chunks: list[EmbeddedChunk] = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [chunk.content for chunk in batch]

        # Dense embeddings via Jina
        dense_vectors = jina.embed_documents(texts)

        # Sparse embeddings via fastembed BM25
        sparse_vectors = sparse_encoder.encode(texts)

        for chunk, dense_vec, (sparse_idx, sparse_val) in zip(
            batch, dense_vectors, sparse_vectors
        ):
            embedded_chunks.append(
                EmbeddedChunk(
                    chunk=chunk,
                    dense_vector=dense_vec,
                    sparse_indices=sparse_idx,
                    sparse_values=sparse_val,
                )
            )

    jina.close()
    return embedded_chunks
