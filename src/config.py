"""
Configuration management for the RAG system.
Loads settings from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def _get_ollama_models() -> list[dict]:
    """Return available Ollama models, or an empty list if Ollama is unreachable."""
    try:
        import requests

        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code != 200:
            return []
        return response.json().get("models", [])
    except Exception:
        return []


def _resolve_ollama_model(env_name: str, preferred_model: str, capability: Optional[str] = None) -> str:
    """Resolve an Ollama model from the environment, falling back to an installed model."""
    requested_model = os.getenv(env_name, preferred_model)
    available_models = _get_ollama_models()

    if not available_models:
        return requested_model

    available_names = [model.get("name", "") for model in available_models]

    def _matches(name: str, candidate: str) -> bool:
        return candidate == name or candidate.split(":")[0] == name.split(":")[0]

    if any(_matches(name, requested_model) for name in available_names):
        return requested_model

    if capability:
        for model in available_models:
            if capability in model.get("capabilities", []):
                return model.get("name", preferred_model)

    return preferred_model


class Config:
    """Central configuration for the RAG system."""
    
    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    EVAL_DATA_DIR: Path = DATA_DIR / "eval"
    
    OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
    INDEXES_DIR: Path = OUTPUTS_DIR / "indexes"
    LOGS_DIR: Path = OUTPUTS_DIR / "logs"
    EVAL_REPORTS_DIR: Path = OUTPUTS_DIR / "eval_reports"
    
    # Ollama configuration
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_LLM_MODEL: str = _resolve_ollama_model("OLLAMA_LLM_MODEL", "qwen2.5:3b", capability="completion")
    OLLAMA_EMBED_MODEL: str = _resolve_ollama_model("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b", capability="embedding")
    
    # Qdrant configuration
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_COLLECTION_NAME: str = os.getenv("QDRANT_COLLECTION_NAME", "rag_chunks")
    
    # Retrieval configuration
    DENSE_TOP_K: int = int(os.getenv("DENSE_TOP_K", "30"))
    BM25_TOP_K: int = int(os.getenv("BM25_TOP_K", "30"))
    HYBRID_TOP_K: int = int(os.getenv("HYBRID_TOP_K", "15"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    
    # Hybrid fusion settings
    HYBRID_ALPHA: float = float(os.getenv("HYBRID_ALPHA", "0.6"))
    HYBRID_METHOD: str = os.getenv("HYBRID_METHOD", "rrf")  # rrf or weighted
    
    # Reranker configuration
    RERANKER_MODEL: str = os.getenv(
        "RERANKER_MODEL", 
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    
    # Chunking configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "700"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    
    # Embedding configuration
    EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "32"))
    EMBED_MAX_RETRIES: int = int(os.getenv("EMBED_MAX_RETRIES", "3"))
    EMBED_RETRY_DELAY: float = float(os.getenv("EMBED_RETRY_DELAY", "1.0"))
    
    # LLM configuration
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1000"))
    
    # Data files
    SYNTHETIC_DOCS_FILE: Path = RAW_DATA_DIR / "synthetic_docs.jsonl"
    CHUNKS_FILE: Path = PROCESSED_DATA_DIR / "chunks.jsonl"
    TEST_QUERIES_FILE: Path = EVAL_DATA_DIR / "test_queries.jsonl"
    
    # Index files
    QDRANT_INDEX_DIR: Path = INDEXES_DIR / "qdrant_metadata"
    BM25_INDEX_FILE: Path = INDEXES_DIR / "bm25_index.pkl"
    
    @classmethod
    def ensure_directories(cls) -> None:
        """Create all necessary directories if they don't exist."""
        directories = [
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.EVAL_DATA_DIR,
            cls.INDEXES_DIR,
            cls.LOGS_DIR,
            cls.EVAL_REPORTS_DIR,
            cls.QDRANT_INDEX_DIR,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_ollama_config(cls) -> bool:
        """
        Validate that Ollama is accessible.
        Returns True if accessible, False otherwise.
        """
        import requests
        
        try:
            response = requests.get(f"{cls.OLLAMA_BASE_URL}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    @classmethod
    def print_config(cls) -> None:
        """Print current configuration for debugging."""
        print("=" * 60)
        print("RAG System Configuration")
        print("=" * 60)
        print(f"Ollama URL: {cls.OLLAMA_BASE_URL}")
        print(f"LLM Model: {cls.OLLAMA_LLM_MODEL}")
        print(f"Embed Model: {cls.OLLAMA_EMBED_MODEL}")
        print(f"Reranker: {cls.RERANKER_MODEL}")
        print(f"Hybrid Method: {cls.HYBRID_METHOD} (alpha={cls.HYBRID_ALPHA})")
        print(f"Retrieval: Dense={cls.DENSE_TOP_K}, BM25={cls.BM25_TOP_K}, "
              f"Hybrid={cls.HYBRID_TOP_K}, Rerank={cls.RERANK_TOP_K}")
        print(f"Chunking: size={cls.CHUNK_SIZE}, overlap={cls.CHUNK_OVERLAP}")
        print("=" * 60)


# Create directories on import
Config.ensure_directories()
