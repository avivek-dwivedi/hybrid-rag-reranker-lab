"""
Evaluation module for RAG system.
Evaluates retrieval quality and answer generation.
"""

import pandas as pd
from typing import Dict, List, Any, Tuple
from pathlib import Path
from tqdm import tqdm

from src.config import Config
from src.utils import load_jsonl, get_timestamp
from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.dense_index import DenseIndex
from src.bm25_index import BM25Index


class RAGEvaluator:
    """Evaluator for RAG system retrieval quality."""
    
    def __init__(
        self,
        dense_index: DenseIndex,
        bm25_index: BM25Index,
        hybrid_search: HybridSearch,
        reranker: Reranker = None
    ):
        """
        Initialize evaluator.
        
        Args:
            dense_index: Dense vector index
            bm25_index: BM25 sparse index
            hybrid_search: Hybrid search instance
            reranker: Optional reranker
        """
        self.dense_index = dense_index
        self.bm25_index = bm25_index
        self.hybrid_search = hybrid_search
        self.reranker = reranker
    
    def calculate_recall_at_k(
        self,
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: int
    ) -> float:
        """
        Calculate Recall@K metric.
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cutoff position
            
        Returns:
            Recall@K score (0-1)
        """
        if not relevant_ids:
            return 0.0
        
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        
        hits = len(retrieved_at_k & relevant_set)
        return hits / len(relevant_set)
    
    def calculate_mrr(
        self,
        retrieved_ids: List[str],
        relevant_ids: List[str]
    ) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR).
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            
        Returns:
            Reciprocal rank (0-1)
        """
        relevant_set = set(relevant_ids)
        
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_set:
                return 1.0 / rank
        
        return 0.0
    
    def calculate_hit_rate_at_k(
        self,
        retrieved_ids: List[str],
        relevant_ids: List[str],
        k: int
    ) -> float:
        """
        Calculate Hit Rate@K (whether at least one relevant doc is in top-k).
        
        Args:
            retrieved_ids: List of retrieved document IDs
            relevant_ids: List of relevant document IDs
            k: Cutoff position
            
        Returns:
            1.0 if hit, 0.0 otherwise
        """
        retrieved_at_k = set(retrieved_ids[:k])
        relevant_set = set(relevant_ids)
        
        return 1.0 if len(retrieved_at_k & relevant_set) > 0 else 0.0
    
    def evaluate_retrieval(
        self,
        test_queries: List[Dict[str, Any]],
        method: str = "hybrid",
        k_values: List[int] = [5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate retrieval quality on test queries.
        
        Args:
            test_queries: List of test query dicts with ground truth
            method: Retrieval method - 'dense', 'bm25', 'hybrid', or 'hybrid_reranked'
            k_values: K values for Recall@K and Hit Rate@K
            
        Returns:
            Dictionary of evaluation metrics
        """
        print(f"Evaluating {method} retrieval on {len(test_queries)} queries...")
        
        recall_scores = {k: [] for k in k_values}
        mrr_scores = []
        hit_rate_scores = {k: [] for k in k_values}
        
        for query_data in tqdm(test_queries, desc=f"Evaluating {method}"):
            query = query_data["query"]
            relevant_doc_ids = query_data["relevant_doc_ids"]
            
            # Get retrieval results based on method
            if method == "dense":
                results = self.dense_index.search(query, top_k=30)
                retrieved_doc_ids = [chunk["doc_id"] for chunk, _, _ in results]
            
            elif method == "bm25":
                results = self.bm25_index.search(query, top_k=30)
                retrieved_doc_ids = [chunk["doc_id"] for chunk, _, _ in results]
            
            elif method == "hybrid":
                results = self.hybrid_search.search(query, final_k=30)
                retrieved_doc_ids = [chunk["doc_id"] for chunk in results]
            
            elif method == "hybrid_reranked":
                if not self.reranker:
                    raise ValueError("Reranker not provided for hybrid_reranked evaluation")
                # Get candidates
                candidates = self.hybrid_search.search(query, final_k=30)
                # Rerank
                reranked = self.reranker.rerank(query, candidates, top_k=30)
                retrieved_doc_ids = [chunk["doc_id"] for chunk in reranked]
            
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # Calculate metrics
            for k in k_values:
                recall = self.calculate_recall_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                recall_scores[k].append(recall)
                
                hit_rate = self.calculate_hit_rate_at_k(retrieved_doc_ids, relevant_doc_ids, k)
                hit_rate_scores[k].append(hit_rate)
            
            mrr = self.calculate_mrr(retrieved_doc_ids, relevant_doc_ids)
            mrr_scores.append(mrr)
        
        # Calculate average metrics
        metrics = {}
        for k in k_values:
            metrics[f"recall@{k}"] = sum(recall_scores[k]) / len(recall_scores[k])
            metrics[f"hit_rate@{k}"] = sum(hit_rate_scores[k]) / len(hit_rate_scores[k])
        
        metrics["mrr@10"] = sum(mrr_scores) / len(mrr_scores)
        
        return metrics
    
    def compare_methods(
        self,
        test_queries_file: Path = Config.TEST_QUERIES_FILE,
        k_values: List[int] = [5, 10]
    ) -> pd.DataFrame:
        """
        Compare all retrieval methods.
        
        Args:
            test_queries_file: Path to test queries file
            k_values: K values for evaluation
            
        Returns:
            DataFrame with comparison results
        """
        # Load test queries
        print(f"Loading test queries from {test_queries_file}...")
        test_queries = load_jsonl(test_queries_file)
        print(f"Loaded {len(test_queries)} test queries")
        
        # Evaluate each method
        methods = ["dense", "bm25", "hybrid"]
        if self.reranker:
            methods.append("hybrid_reranked")
        
        results = []
        
        for method in methods:
            print(f"\n{'='*70}")
            metrics = self.evaluate_retrieval(test_queries, method, k_values)
            metrics["method"] = method
            results.append(metrics)
            
            # Print results
            print(f"\n{method.upper()} Results:")
            for metric, value in metrics.items():
                if metric != "method":
                    print(f"  {metric}: {value:.4f}")
        
        # Create DataFrame
        df = pd.DataFrame(results)
        
        # Reorder columns
        cols = ["method"] + [c for c in df.columns if c != "method"]
        df = df[cols]
        
        return df
    
    def save_evaluation_results(
        self,
        df: pd.DataFrame,
        output_dir: Path = Config.EVAL_REPORTS_DIR
    ) -> Path:
        """
        Save evaluation results to CSV.
        
        Args:
            df: Results DataFrame
            output_dir: Output directory
            
        Returns:
            Path to saved file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = get_timestamp()
        output_file = output_dir / f"retrieval_eval_{timestamp}.csv"
        
        df.to_csv(output_file, index=False)
        print(f"\n✅ Evaluation results saved to {output_file}")
        
        return output_file
    
    def run_full_evaluation(self) -> pd.DataFrame:
        """
        Run complete evaluation and save results.
        
        Returns:
            DataFrame with results
        """
        print("="*70)
        print("Running Full RAG Evaluation")
        print("="*70)
        
        # Compare methods
        df = self.compare_methods()
        
        # Save results
        self.save_evaluation_results(df)
        
        # Print summary
        print("\n" + "="*70)
        print("Evaluation Summary")
        print("="*70)
        print(df.to_string(index=False))
        print("="*70)
        
        return df


if __name__ == "__main__":
    from src.embeddings import OllamaEmbeddings
    
    # Load indexes
    print("Loading indexes...")
    embeddings_client = OllamaEmbeddings()
    
    dense_index = DenseIndex(embeddings_client)
    dense_index.load_index()
    
    bm25_index = BM25Index()
    bm25_index.load_index()
    
    # Initialize components
    hybrid_search = HybridSearch(dense_index, bm25_index)
    reranker = Reranker()
    
    # Initialize evaluator
    evaluator = RAGEvaluator(dense_index, bm25_index, hybrid_search, reranker)
    
    # Run evaluation
    evaluator.run_full_evaluation()
