"""
BM25 sparse index for keyword-based retrieval.
Implements BM25 algorithm using rank-bm25 library.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from rank_bm25 import BM25Okapi

from src.config import Config
from src.utils import load_jsonl, simple_tokenize


class BM25Index:
    """BM25-based sparse index for keyword search."""
    
    def __init__(self):
        """Initialize BM25 index."""
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []
    
    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Build BM25 index from chunks.
        
        Args:
            chunks: List of chunk dictionaries with 'text' field
        """
        print(f"Building BM25 index for {len(chunks)} chunks...")
        
        # Store chunks
        self.chunks = chunks
        
        # Tokenize all chunk texts
        print("Tokenizing texts...")
        self.tokenized_corpus = []
        for chunk in chunks:
            tokens = simple_tokenize(chunk["text"])
            self.tokenized_corpus.append(tokens)
        
        # Build BM25 index
        print("Building BM25 index...")
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        print(f"✅ BM25 index built successfully! Total documents: {len(self.chunks)}")
    
    def save_index(self, index_file: Path = Config.BM25_INDEX_FILE) -> None:
        """
        Save BM25 index and chunk metadata.
        
        Args:
            index_file: Path to save index file
        """
        index_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Save everything needed to restore the index
        data = {
            "bm25": self.bm25,
            "chunks": self.chunks,
            "tokenized_corpus": self.tokenized_corpus
        }
        
        with open(index_file, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"✅ BM25 index saved to {index_file}")
    
    def load_index(self, index_file: Path = Config.BM25_INDEX_FILE) -> None:
        """
        Load BM25 index and chunk metadata.
        
        Args:
            index_file: Path to index file
        """
        if not index_file.exists():
            raise FileNotFoundError(f"Index file not found: {index_file}")
        
        with open(index_file, 'rb') as f:
            data = pickle.load(f)
        
        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
        self.tokenized_corpus = data["tokenized_corpus"]
        
        print(f"✅ BM25 index loaded from {index_file}")
        print(f"   Total documents: {len(self.chunks)}")
    
    def search(
        self,
        query: str,
        top_k: int = Config.BM25_TOP_K
    ) -> List[Tuple[Dict[str, Any], float, int]]:
        """
        Search for relevant chunks using BM25.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            
        Returns:
            List of tuples (chunk, score, rank) sorted by relevance
        """
        if self.bm25 is None:
            raise RuntimeError("Index not built or loaded. Call build_index() or load_index() first.")
        
        # Tokenize query
        query_tokens = simple_tokenize(query)
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = scores.argsort()[::-1][:top_k]
        
        # Prepare results
        results = []
        for rank, idx in enumerate(top_indices, 1):
            chunk = self.chunks[idx].copy()
            score = float(scores[idx])
            results.append((chunk, score, rank))
        
        return results
    
    def build_and_save(
        self,
        chunks_file: Path = Config.CHUNKS_FILE,
        index_file: Path = Config.BM25_INDEX_FILE
    ) -> None:
        """
        Convenience method to build and save index from chunks file.
        
        Args:
            chunks_file: Path to chunks JSONL file
            index_file: Path to save index file
        """
        print(f"Loading chunks from {chunks_file}...")
        chunks = load_jsonl(chunks_file)
        
        self.build_index(chunks)
        self.save_index(index_file)
        
        print("\n" + "="*60)
        print("BM25 Index Build Summary")
        print("="*60)
        print(f"Total chunks indexed: {len(self.chunks)}")
        print(f"Tokenization: Lowercase + alphanumeric")
        print(f"Algorithm: BM25 Okapi")
        print(f"Index location: {index_file}")
        print("="*60)


if __name__ == "__main__":
    # Test building and searching the index
    bm25_index = BM25Index()
    
    # Build index from chunks
    print("="*60)
    bm25_index.build_and_save()
    
    # Test search
    print("\n" + "="*60)
    print("Testing search...")
    print("="*60)
    
    test_queries = [
        "hybrid search RAG",
        "BM25 algorithm",
        "vector embeddings"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = bm25_index.search(query, top_k=3)
        
        print(f"Top {len(results)} results:")
        for chunk, score, rank in results:
            print(f"  Rank {rank} (score: {score:.4f}): {chunk['title']}")
