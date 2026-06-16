"""
Hybrid search combining dense and sparse retrieval.
Implements Reciprocal Rank Fusion (RRF) and weighted score fusion.
"""

from typing import Dict, List, Any, Tuple, Optional
from collections import defaultdict

from src.config import Config
from src.dense_index import DenseIndex
from src.bm25_index import BM25Index
from src.utils import normalize_scores


class HybridSearch:
    """Hybrid search combining dense (Qdrant) and sparse (BM25) retrieval."""
    
    def __init__(
        self,
        dense_index: DenseIndex,
        bm25_index: BM25Index,
        alpha: float = Config.HYBRID_ALPHA,
        method: str = Config.HYBRID_METHOD
    ):
        """
        Initialize hybrid search.
        
        Args:
            dense_index: Dense vector index
            bm25_index: BM25 sparse index
            alpha: Weight for dense search in weighted fusion (0-1)
            method: Fusion method - 'rrf' or 'weighted'
        """
        self.dense_index = dense_index
        self.bm25_index = bm25_index
        self.alpha = alpha
        self.method = method
    
    def reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[Dict[str, Any], float, int]],
        bm25_results: List[Tuple[Dict[str, Any], float, int]],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF Score = 1 / (k + rank)
        
        Args:
            dense_results: Dense retrieval results (chunk, score, rank)
            bm25_results: BM25 retrieval results (chunk, score, rank)
            k: RRF constant (default=60, as in literature)
            
        Returns:
            List of chunks with combined scores, sorted by RRF score
        """
        # Calculate RRF scores for each chunk
        rrf_scores = defaultdict(float)
        chunk_data = {}  # Store chunk info
        dense_ranks = {}
        bm25_ranks = {}
        
        # Process dense results
        for chunk, score, rank in dense_results:
            chunk_id = chunk["chunk_id"]
            rrf_scores[chunk_id] += 1.0 / (k + rank)
            chunk_data[chunk_id] = chunk
            dense_ranks[chunk_id] = rank
        
        # Process BM25 results
        for chunk, score, rank in bm25_results:
            chunk_id = chunk["chunk_id"]
            rrf_scores[chunk_id] += 1.0 / (k + rank)
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = chunk
            bm25_ranks[chunk_id] = rank
        
        # Sort by RRF score
        sorted_chunks = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Prepare results with metadata
        results = []
        for chunk_id, rrf_score in sorted_chunks:
            chunk = chunk_data[chunk_id].copy()
            chunk["hybrid_score"] = rrf_score
            chunk["fusion_method"] = "rrf"
            chunk["dense_rank"] = dense_ranks.get(chunk_id, None)
            chunk["bm25_rank"] = bm25_ranks.get(chunk_id, None)
            results.append(chunk)
        
        return results
    
    def weighted_score_fusion(
        self,
        dense_results: List[Tuple[Dict[str, Any], float, int]],
        bm25_results: List[Tuple[Dict[str, Any], float, int]],
        alpha: float
    ) -> List[Dict[str, Any]]:
        """
        Combine results using weighted score fusion.
        
        Hybrid Score = alpha * norm(dense_score) + (1 - alpha) * norm(bm25_score)
        
        Args:
            dense_results: Dense retrieval results (chunk, score, rank)
            bm25_results: BM25 retrieval results (chunk, score, rank)
            alpha: Weight for dense search (0-1)
            
        Returns:
            List of chunks with combined scores, sorted by hybrid score
        """
        # Extract scores for normalization
        dense_scores = {chunk["chunk_id"]: score for chunk, score, _ in dense_results}
        bm25_scores = {chunk["chunk_id"]: score for chunk, score, _ in bm25_results}
        
        # Normalize scores to 0-1 range
        if dense_scores:
            dense_score_list = list(dense_scores.values())
            norm_dense = normalize_scores(dense_score_list)
            dense_scores_norm = dict(zip(dense_scores.keys(), norm_dense))
        else:
            dense_scores_norm = {}
        
        if bm25_scores:
            bm25_score_list = list(bm25_scores.values())
            norm_bm25 = normalize_scores(bm25_score_list)
            bm25_scores_norm = dict(zip(bm25_scores.keys(), norm_bm25))
        else:
            bm25_scores_norm = {}
        
        # Calculate hybrid scores
        hybrid_scores = {}
        chunk_data = {}
        dense_ranks = {}
        bm25_ranks = {}
        
        # Collect all unique chunk IDs
        all_chunk_ids = set(dense_scores.keys()) | set(bm25_scores.keys())
        
        for chunk_id in all_chunk_ids:
            # Get normalized scores (0 if not present)
            dense_norm = dense_scores_norm.get(chunk_id, 0.0)
            bm25_norm = bm25_scores_norm.get(chunk_id, 0.0)
            
            # Calculate weighted hybrid score
            hybrid_score = alpha * dense_norm + (1 - alpha) * bm25_norm
            hybrid_scores[chunk_id] = hybrid_score
        
        # Store chunk data and ranks
        for chunk, score, rank in dense_results:
            chunk_id = chunk["chunk_id"]
            chunk_data[chunk_id] = chunk
            dense_ranks[chunk_id] = rank
        
        for chunk, score, rank in bm25_results:
            chunk_id = chunk["chunk_id"]
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = chunk
            bm25_ranks[chunk_id] = rank
        
        # Sort by hybrid score
        sorted_chunks = sorted(
            hybrid_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Prepare results with metadata
        results = []
        for chunk_id, hybrid_score in sorted_chunks:
            chunk = chunk_data[chunk_id].copy()
            chunk["hybrid_score"] = hybrid_score
            chunk["fusion_method"] = "weighted"
            chunk["alpha"] = alpha
            chunk["dense_rank"] = dense_ranks.get(chunk_id, None)
            chunk["bm25_rank"] = bm25_ranks.get(chunk_id, None)
            chunk["dense_score_norm"] = dense_scores_norm.get(chunk_id, 0.0)
            chunk["bm25_score_norm"] = bm25_scores_norm.get(chunk_id, 0.0)
            results.append(chunk)
        
        return results
    
    def search(
        self,
        query: str,
        top_k_dense: int = Config.DENSE_TOP_K,
        top_k_bm25: int = Config.BM25_TOP_K,
        final_k: int = Config.HYBRID_TOP_K,
        method: Optional[str] = None,
        alpha: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search.
        
        Args:
            query: Query text
            top_k_dense: Number of results from dense search
            top_k_bm25: Number of results from BM25 search
            final_k: Number of final results to return
            method: Fusion method ('rrf' or 'weighted'), uses instance default if None
            alpha: Weight for dense search (only for weighted), uses instance default if None
            
        Returns:
            List of top-k chunks sorted by hybrid score
        """
        # Use instance defaults if not specified
        method = method or self.method
        alpha = alpha if alpha is not None else self.alpha
        
        # Get dense results
        dense_results = self.dense_index.search(query, top_k=top_k_dense)
        
        # Get BM25 results
        bm25_results = self.bm25_index.search(query, top_k=top_k_bm25)
        
        # Combine using selected method
        if method == "rrf":
            combined_results = self.reciprocal_rank_fusion(dense_results, bm25_results)
        elif method == "weighted":
            combined_results = self.weighted_score_fusion(dense_results, bm25_results, alpha)
        else:
            raise ValueError(f"Unknown fusion method: {method}. Use 'rrf' or 'weighted'")
        
        # Return top-k results
        return combined_results[:final_k]
    
    def compare_methods(
        self,
        query: str,
        top_k: int = 5
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Compare retrieval results from different methods.
        
        Args:
            query: Query text
            top_k: Number of results for each method
            
        Returns:
            Dictionary with results from each method
        """
        # Dense only
        dense_results = self.dense_index.search(query, top_k=top_k)
        dense_chunks = [chunk for chunk, score, rank in dense_results]
        
        # BM25 only
        bm25_results = self.bm25_index.search(query, top_k=top_k)
        bm25_chunks = [chunk for chunk, score, rank in bm25_results]
        
        # Hybrid RRF
        hybrid_rrf = self.search(query, final_k=top_k, method="rrf")
        
        # Hybrid weighted
        hybrid_weighted = self.search(query, final_k=top_k, method="weighted")
        
        return {
            "dense": dense_chunks,
            "bm25": bm25_chunks,
            "hybrid_rrf": hybrid_rrf,
            "hybrid_weighted": hybrid_weighted
        }


if __name__ == "__main__":
    from src.embeddings import OllamaEmbeddings
    
    # Load indexes
    print("Loading indexes...")
    embeddings_client = OllamaEmbeddings()
    
    dense_index = DenseIndex(embeddings_client)
    dense_index.load_index()
    
    bm25_index = BM25Index()
    bm25_index.load_index()
    
    # Initialize hybrid search
    hybrid_search = HybridSearch(dense_index, bm25_index)
    
    # Test queries
    test_queries = [
        "What is hybrid search in RAG?",
        "BM25 algorithm for keyword matching",
        "How to optimize vector embeddings?"
    ]
    
    for query in test_queries:
        print("\n" + "="*70)
        print(f"Query: {query}")
        print("="*70)
        
        # Compare methods
        results = hybrid_search.compare_methods(query, top_k=3)
        
        print("\n--- Dense Only ---")
        for i, chunk in enumerate(results["dense"], 1):
            print(f"{i}. {chunk['title']}")
        
        print("\n--- BM25 Only ---")
        for i, chunk in enumerate(results["bm25"], 1):
            print(f"{i}. {chunk['title']}")
        
        print("\n--- Hybrid RRF ---")
        for i, chunk in enumerate(results["hybrid_rrf"], 1):
            print(f"{i}. {chunk['title']} (score: {chunk['hybrid_score']:.4f})")
        
        print("\n--- Hybrid Weighted ---")
        for i, chunk in enumerate(results["hybrid_weighted"], 1):
            print(f"{i}. {chunk['title']} (score: {chunk['hybrid_score']:.4f})")
