"""
Cross-encoder reranker for improving retrieval quality.
Uses sentence-transformers cross-encoder for query-document scoring.
"""

from typing import Dict, List, Any, Tuple
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from src.config import Config


class Reranker:
    """Cross-encoder based reranker for refining retrieval results."""
    
    def __init__(self, model_name: str = Config.RERANKER_MODEL):
        """
        Initialize reranker.
        
        Args:
            model_name: Name of the cross-encoder model
        """
        self.model_name = model_name
        print(f"Loading reranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        print(f"✅ Reranker model loaded successfully!")
    
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = Config.RERANK_TOP_K,
        show_progress: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidate chunks using cross-encoder.
        
        Args:
            query: Query text
            candidates: List of candidate chunks from first-stage retrieval
            top_k: Number of top results to return
            show_progress: Whether to show progress bar
            
        Returns:
            List of top-k reranked chunks with scores
        """
        if not candidates:
            return []
        
        # Prepare query-document pairs
        pairs = [[query, chunk["text"]] for chunk in candidates]
        
        # Get cross-encoder scores
        if show_progress:
            print("Reranking candidates...")
        
        scores = self.model.predict(
            pairs,
            show_progress_bar=show_progress
        )
        
        # Combine chunks with scores
        scored_chunks = []
        for chunk, score in zip(candidates, scores):
            chunk_copy = chunk.copy()
            # Store original hybrid score if present
            chunk_copy["original_hybrid_score"] = chunk.get("hybrid_score", None)
            chunk_copy["reranker_score"] = float(score)
            scored_chunks.append(chunk_copy)
        
        # Sort by reranker score
        scored_chunks.sort(key=lambda x: x["reranker_score"], reverse=True)
        
        # Add final rank
        for rank, chunk in enumerate(scored_chunks[:top_k], 1):
            chunk["final_rank"] = rank
        
        return scored_chunks[:top_k]
    
    def rerank_with_comparison(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = Config.RERANK_TOP_K
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Rerank and provide comparison metrics.
        
        Args:
            query: Query text
            candidates: List of candidate chunks
            top_k: Number of top results
            
        Returns:
            Tuple of (reranked_chunks, comparison_stats)
        """
        # Store original ranks
        for idx, chunk in enumerate(candidates, 1):
            chunk["original_rank"] = idx
        
        # Rerank
        reranked = self.rerank(query, candidates, top_k)
        
        # Calculate comparison statistics
        rank_changes = []
        for chunk in reranked:
            if "original_rank" in chunk:
                change = chunk["original_rank"] - chunk["final_rank"]
                rank_changes.append(abs(change))
        
        # Count how many top-k results are new (not in original top-k)
        original_top_k_ids = {c["chunk_id"] for c in candidates[:top_k]}
        reranked_top_k_ids = {c["chunk_id"] for c in reranked}
        new_in_top_k = len(reranked_top_k_ids - original_top_k_ids)
        
        stats = {
            "avg_rank_change": sum(rank_changes) / len(rank_changes) if rank_changes else 0,
            "max_rank_change": max(rank_changes) if rank_changes else 0,
            "new_in_top_k": new_in_top_k,
            "top_k_overlap": len(original_top_k_ids & reranked_top_k_ids)
        }
        
        return reranked, stats
    
    def batch_rerank(
        self,
        queries: List[str],
        candidates_list: List[List[Dict[str, Any]]],
        top_k: int = Config.RERANK_TOP_K,
        show_progress: bool = True
    ) -> List[List[Dict[str, Any]]]:
        """
        Rerank multiple queries in batch.
        
        Args:
            queries: List of queries
            candidates_list: List of candidate lists (one per query)
            top_k: Number of top results per query
            show_progress: Whether to show progress bar
            
        Returns:
            List of reranked results (one list per query)
        """
        results = []
        
        iterator = zip(queries, candidates_list)
        if show_progress:
            iterator = tqdm(
                list(iterator),
                desc="Reranking queries"
            )
        
        for query, candidates in iterator:
            reranked = self.rerank(query, candidates, top_k, show_progress=False)
            results.append(reranked)
        
        return results


if __name__ == "__main__":
    # Test the reranker
    from src.hybrid_search import HybridSearch
    from src.dense_index import DenseIndex
    from src.bm25_index import BM25Index
    from src.embeddings import OllamaEmbeddings
    
    print("Loading indexes...")
    embeddings_client = OllamaEmbeddings()
    dense_index = DenseIndex(embeddings_client)
    dense_index.load_index()
    
    bm25_index = BM25Index()
    bm25_index.load_index()
    
    hybrid_search = HybridSearch(dense_index, bm25_index)
    
    # Initialize reranker
    reranker = Reranker()
    
    # Test query
    query = "What is hybrid search in RAG?"
    print(f"\n{'='*70}")
    print(f"Query: {query}")
    print('='*70)
    
    # Get hybrid search results (more candidates for reranking)
    print("\nRetrieving candidates with hybrid search...")
    candidates = hybrid_search.search(query, final_k=15)
    
    print(f"\n--- Top 5 Before Reranking ---")
    for i, chunk in enumerate(candidates[:5], 1):
        score = chunk.get("hybrid_score", 0)
        print(f"{i}. {chunk['title']}")
        print(f"   Hybrid Score: {score:.4f}")
    
    # Rerank
    print(f"\nReranking {len(candidates)} candidates...")
    reranked, stats = reranker.rerank_with_comparison(query, candidates, top_k=5)
    
    print(f"\n--- Top 5 After Reranking ---")
    for chunk in reranked:
        print(f"{chunk['final_rank']}. {chunk['title']}")
        print(f"   Reranker Score: {chunk['reranker_score']:.4f}")
        print(f"   Original Rank: {chunk.get('original_rank', 'N/A')}")
        if chunk.get('original_rank'):
            change = chunk['original_rank'] - chunk['final_rank']
            if change > 0:
                print(f"   ↑ Moved up {change} positions")
            elif change < 0:
                print(f"   ↓ Moved down {abs(change)} positions")
    
    print(f"\n--- Reranking Statistics ---")
    print(f"Average rank change: {stats['avg_rank_change']:.2f}")
    print(f"Maximum rank change: {stats['max_rank_change']}")
    print(f"New chunks in top-5: {stats['new_in_top_k']}")
    print(f"Top-5 overlap: {stats['top_k_overlap']}")
