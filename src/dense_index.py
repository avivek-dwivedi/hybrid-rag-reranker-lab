"""
Dense vector index using Qdrant.
Handles building, saving, loading, and searching the dense vector index.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from src.config import Config
from src.embeddings import OllamaEmbeddings
from src.utils import load_jsonl


class DenseIndex:
    """Qdrant-based dense vector index for semantic search."""
    
    def __init__(self, embeddings_client: Optional[OllamaEmbeddings] = None):
        """
        Initialize dense index.
        
        Args:
            embeddings_client: Optional embeddings client (will create if not provided)
        """
        self.embeddings_client = embeddings_client or OllamaEmbeddings()
        self.client: Optional[QdrantClient] = None
        self.collection_name = Config.QDRANT_COLLECTION_NAME
        self.chunks: List[Dict[str, Any]] = []
        self.dimension: Optional[int] = None
    
    def _connect(self) -> None:
        """Connect to Qdrant server."""
        if self.client is None:
            self.client = QdrantClient(
                host=Config.QDRANT_HOST,
                port=Config.QDRANT_PORT
            )
    
    def build_index(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> None:
        """
        Build Qdrant index from chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
            show_progress: Whether to show progress bar
        """
        print(f"Building dense index for {len(chunks)} chunks...")
        
        # Connect to Qdrant
        self._connect()
        
        # Store chunks
        self.chunks = chunks
        
        # Extract texts
        texts = [chunk["text"] for chunk in chunks]
        
        # Get embeddings
        print("Generating embeddings...")
        embeddings = self.embeddings_client.batch_embed_texts(
            texts,
            show_progress=show_progress
        )
        
        self.dimension = len(embeddings[0])
        
        print(f"Building Qdrant collection (dimension={self.dimension})...")
        
        # Create or recreate collection
        try:
            self.client.delete_collection(collection_name=self.collection_name)
        except:
            pass  # Collection doesn't exist yet
        
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dimension,
                distance=Distance.COSINE
            )
        )
        
        # Prepare points for upload
        points = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point = PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk.get("chunk_index", 0),
                    "text": chunk["text"],
                    "title": chunk["title"],
                    "category": chunk["category"],
                    "metadata": chunk.get("metadata", {}),
                    "source_type": chunk.get("source_type", "unknown"),
                    "created_at": chunk.get("created_at", "")
                }
            )
            points.append(point)
        
        # Upload in batches
        batch_size = 100
        for i in tqdm(range(0, len(points), batch_size), desc="Uploading to Qdrant"):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch
            )
        
        # Get collection info
        collection_info = self.client.get_collection(collection_name=self.collection_name)
        print(f"✅ Dense index built successfully! Total vectors: {collection_info.points_count}")
    
    def save_index(self, index_dir: Path = Config.QDRANT_INDEX_DIR) -> None:
        """
        Save Qdrant metadata (Qdrant stores vectors itself).
        
        Args:
            index_dir: Directory to save metadata files
        """
        index_dir.mkdir(parents=True, exist_ok=True)
        
        # Save chunks metadata for reference
        chunks_file = index_dir / "chunks.pkl"
        with open(chunks_file, 'wb') as f:
            pickle.dump(self.chunks, f)
        print(f"✅ Chunks metadata saved to {chunks_file}")
        
        # Save config
        config_file = index_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump({
                "dimension": self.dimension,
                "num_chunks": len(self.chunks),
                "model": self.embeddings_client.model,
                "collection_name": self.collection_name,
                "qdrant_host": Config.QDRANT_HOST,
                "qdrant_port": Config.QDRANT_PORT
            }, f, indent=2)
        print(f"✅ Index config saved to {config_file}")
        print(f"ℹ️  Vectors are stored in Qdrant at {Config.QDRANT_HOST}:{Config.QDRANT_PORT}")
    
    def load_index(self, index_dir: Path = Config.QDRANT_INDEX_DIR) -> None:
        """
        Load Qdrant connection and chunk metadata.
        
        Args:
            index_dir: Directory containing metadata files
        """
        # Connect to Qdrant
        self._connect()
        
        # Check if collection exists
        try:
            collection_info = self.client.get_collection(collection_name=self.collection_name)
            print(f"✅ Connected to Qdrant collection '{self.collection_name}'")
            print(f"   Vectors: {collection_info.points_count}")
        except Exception as e:
            raise FileNotFoundError(
                f"Qdrant collection '{self.collection_name}' not found. "
                f"Run build-indexes first. Error: {e}"
            )
        
        # Load chunks metadata
        chunks_file = index_dir / "chunks.pkl"
        if chunks_file.exists():
            with open(chunks_file, 'rb') as f:
                self.chunks = pickle.load(f)
            print(f"✅ Chunks metadata loaded ({len(self.chunks)} chunks)")
        
        # Load config
        config_file = index_dir / "config.json"
        if config_file.exists():
            with open(config_file, 'r') as f:
                config = json.load(f)
                self.dimension = config["dimension"]
            print(f"✅ Index dimension: {self.dimension}")
    
    def search(
        self,
        query: str,
        top_k: int = Config.DENSE_TOP_K
    ) -> List[Tuple[Dict[str, Any], float, int]]:
        """
        Search for similar chunks using dense retrieval.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            
        Returns:
            List of tuples (chunk, score, rank) sorted by relevance
        """
        if self.client is None:
            raise RuntimeError("Not connected to Qdrant. Call build_index() or load_index() first.")
        
        # Get query embedding
        query_embedding = self.embeddings_client.get_embedding(query)
        
        # Search in Qdrant.
        # Newer qdrant-client versions expose query_points instead of search.
        if hasattr(self.client, "search"):
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                with_payload=True
            )
        else:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=top_k,
                with_payload=True
            )
            search_results = getattr(response, "points", response)
        
        # Prepare results
        results = []
        for rank, hit in enumerate(search_results, 1):
            # Reconstruct chunk from payload
            chunk = {
                "chunk_id": hit.payload["chunk_id"],
                "doc_id": hit.payload["doc_id"],
                "chunk_index": hit.payload.get("chunk_index", 0),
                "text": hit.payload["text"],
                "title": hit.payload["title"],
                "category": hit.payload["category"],
                "metadata": hit.payload.get("metadata", {}),
                "source_type": hit.payload.get("source_type", "unknown"),
                "created_at": hit.payload.get("created_at", "")
            }
            results.append((chunk, float(hit.score), rank))
        
        return results
    
    def build_and_save(
        self,
        chunks_file: Path = Config.CHUNKS_FILE,
        index_dir: Path = Config.QDRANT_INDEX_DIR
    ) -> None:
        """
        Convenience method to build and save index from chunks file.
        
        Args:
            chunks_file: Path to chunks JSONL file
            index_dir: Directory to save metadata
        """
        print(f"Loading chunks from {chunks_file}...")
        chunks = load_jsonl(chunks_file)
        
        self.build_index(chunks)
        self.save_index(index_dir)
        
        print("\n" + "="*60)
        print("Dense Index Build Summary")
        print("="*60)
        print(f"Total chunks indexed: {len(self.chunks)}")
        print(f"Embedding dimension: {self.dimension}")
        print(f"Vector Database: Qdrant (cosine similarity)")
        print(f"Collection: {self.collection_name}")
        print(f"Qdrant Server: {Config.QDRANT_HOST}:{Config.QDRANT_PORT}")
        print(f"Metadata location: {index_dir}")
        print("="*60)
