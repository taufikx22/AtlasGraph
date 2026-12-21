"""Application settings loaded from environment variables and .env with safe defaults."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def load_dotenv_safe(env_path: Path | None = None) -> None:
    """Populate os.environ from .env without overwriting existing variables or printing values.

    Explicitly ignores GEMINI_API_KEY / GOOGLE_API_KEY per project configuration.
    """
    path = env_path or (ROOT_DIR / ".env")
    if not path.exists():
        return
    ignored = {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key in ignored or not key:
            continue
        cleaned = val.strip().strip('"').strip("'")
        if key not in os.environ and cleaned:
            os.environ[key] = cleaned


load_dotenv_safe()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ATLASGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "test", "production"] = "development"
    backend: Literal["local", "prod"] = "local"
    log_level: str = "INFO"

    # Security & Auth
    api_key: str = ""
    public_demo: bool = True
    default_tenant: str = "meridian"
    enable_raw_doc_logs: bool = False

    # Paths
    root_dir: Path = ROOT_DIR
    raw_data_dir: Path = ROOT_DIR / "data" / "raw"
    normalized_data_dir: Path = ROOT_DIR / "data" / "normalized"
    chunks_data_dir: Path = ROOT_DIR / "data" / "chunks"
    index_data_dir: Path = ROOT_DIR / "data" / "index"
    eval_data_dir: Path = ROOT_DIR / "data" / "eval"
    ontology_path: Path = ROOT_DIR / "graph" / "ontology" / "ontology.yaml"
    templates_path: Path = ROOT_DIR / "graph" / "cypher" / "templates.yaml"
    golden_eval_path: Path = ROOT_DIR / "evals" / "golden.jsonl"
    latest_report_path: Path = ROOT_DIR / "evals" / "reports" / "latest_report.json"

    # LLM Provider Abstraction (Groq, NVIDIA NIM, Munito; Gemini intentionally excluded)
    llm_provider: Literal["deterministic", "auto", "groq", "nvidia", "munito"] = "deterministic"
    llm_timeout_seconds: float = 30.0

    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-120b"
    groq_input_cost_per_1k: float = 0.00015
    groq_output_cost_per_1k: float = 0.00060

    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "qwen/qwen4-35b-a3b"
    nvidia_input_cost_per_1k: float = 0.00020
    nvidia_output_cost_per_1k: float = 0.00080

    munito_base_url: str = "https://api.munito.ai/inference/v1"
    munito_model: str = "deepseek-ai/deepseek-v4-flash"
    munito_input_cost_per_1k: float = 0.00014
    munito_output_cost_per_1k: float = 0.00028

    # Embedding Provider Abstraction
    embedding_provider: Literal["tfidf", "st_minilm", "nvidia"] = "tfidf"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    nvidia_embed_model: str = "nvidia/llama-3.2-nv-embedqa-1b-v1"
    embedding_dim: int = 384

    # PostgreSQL + pgvector (used when backend="prod")
    postgres_dsn: str = "postgresql://atlas:atlas@localhost:5432/atlasgraph"
    pgvector_ef_search: int = 64

    # Neo4j (used when backend="prod")
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "atlasgraph-dev-password"
    neo4j_database: str = "neo4j"

    # Chunking
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120

    # Retrieval & Generation
    default_top_k: int = 8
    router_hybrid_threshold: float = 0.72
    max_context_chars: int = 12000
    max_graph_hops: int = 3
    graph_limit: int = 60
    enable_reranker: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv_safe()
    return Settings()
