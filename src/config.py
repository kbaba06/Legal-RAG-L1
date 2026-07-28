"""Application configuration via environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration loaded from .env file."""

    # Groq
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"

    # Jina AI
    jina_api_key: str
    jina_embedding_model: str = "jina-embeddings-v3"
    jina_reranker_model: str = "jina-reranker-v3"
    jina_embedding_url: str = "https://api.jina.ai/v1/embeddings"
    jina_reranker_url: str = "https://api.jina.ai/v1/rerank"

    # Qdrant
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "tenk_filings"

    # Neo4j
    neo4j_uri: str
    neo4j_user: str = "neo4j"
    neo4j_password: str
    neo4j_database: str = "neo4j"
    graph_query_timeout_s: int = 10

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64
    parent_chunk_size: int = 2048

    # Retrieval
    retrieval_top_k: int = 20
    rerank_top_n: int = 7

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
