"""Jina Reranker v3 for post-retrieval reranking."""

import httpx

from src.config import settings


class JinaReranker:
    """Jina AI Cloud Reranker v3 client.

    Takes a query and list of documents, returns them reordered
    by relevance with confidence scores.
    """

    def __init__(self):
        self.api_key = settings.jina_api_key
        self.model = settings.jina_reranker_model
        self.url = settings.jina_reranker_url
        self._client = httpx.Client(timeout=30.0)

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_n: int | None = None,
    ) -> list[dict]:
        """Rerank retrieved documents using Jina Reranker v3.

        Args:
            query: The search query.
            documents: List of result dicts (must have 'content' key).
            top_n: Number of top results to return after reranking.

        Returns:
            Reranked list of documents (top_n results).
        """
        top_n = top_n or settings.rerank_top_n

        if not documents:
            return []

        # Prepare texts for reranking
        texts = [doc["content"] for doc in documents]

        response = self._client.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "query": query,
                "documents": texts,
                "top_n": top_n,
            },
        )
        response.raise_for_status()
        data = response.json()

        # Map reranked results back to original documents
        reranked = []
        for result in data["results"]:
            idx = result["index"]
            doc = documents[idx].copy()
            doc["rerank_score"] = result["relevance_score"]
            reranked.append(doc)

        return reranked

    def close(self):
        self._client.close()
