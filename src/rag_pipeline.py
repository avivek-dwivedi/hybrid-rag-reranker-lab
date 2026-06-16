"""
Complete RAG pipeline combining retrieval, reranking, and generation.
"""

from typing import Dict, List, Any, Optional

from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.ollama_llm import OllamaLLM
from src.config import Config


class RAGPipeline:
    """Complete RAG pipeline with hybrid search, reranking, and LLM generation."""
    
    def __init__(
        self,
        hybrid_search: HybridSearch,
        reranker: Optional[Reranker] = None,
        llm: Optional[OllamaLLM] = None,
        use_reranker: bool = True
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            hybrid_search: Hybrid search instance
            reranker: Optional reranker instance
            llm: Optional LLM instance
            use_reranker: Whether to use reranker
        """
        self.hybrid_search = hybrid_search
        self.use_reranker = use_reranker and reranker is not None
        self.reranker = reranker
        self.llm = llm or OllamaLLM()
    
    def retrieve(
        self,
        query: str,
        top_k_candidates: int = 15,
        final_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: User query
            top_k_candidates: Number of candidates from hybrid search
            final_k: Number of final chunks to return
            
        Returns:
            List of relevant chunks
        """
        # Get hybrid search results
        candidates = self.hybrid_search.search(query, final_k=top_k_candidates)
        
        # Apply reranking if enabled
        if self.use_reranker and self.reranker:
            chunks = self.reranker.rerank(query, candidates, top_k=final_k)
        else:
            chunks = candidates[:final_k]
        
        return chunks
    
    def build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Build context string from retrieved chunks.
        
        Args:
            chunks: List of retrieved chunks
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            context_part = f"[Source {i}]\n"
            context_part += f"Title: {chunk['title']}\n"
            context_part += f"Category: {chunk['category']}\n"
            context_part += f"Content: {chunk['text']}\n"
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def build_prompt(self, query: str, context: str) -> str:
        """
        Build RAG prompt with context and query.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Complete prompt
        """
        prompt = f"""You are a helpful AI assistant specializing in AI engineering, RAG systems, LLMOps, and MLOps.

Answer the user's question using ONLY the information provided in the context below. 

If the context does not contain enough information to answer the question, respond with:
"I don't have enough information in the provided context to answer this question."

Your answer should:
1. Provide a direct, clear answer to the question
2. Include specific evidence from the context
3. Cite which sources you used (e.g., "According to Source 1...")
4. Be concise but complete

Context:
{context}

Question:
{query}

Answer:"""
        
        return prompt
    
    def generate_answer(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        temperature: float = Config.LLM_TEMPERATURE,
        max_tokens: int = Config.LLM_MAX_TOKENS
    ) -> str:
        """
        Generate answer using LLM.
        
        Args:
            query: User query
            chunks: Retrieved chunks
            temperature: LLM temperature
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated answer
        """
        # Build context and prompt
        context = self.build_context(chunks)
        prompt = self.build_prompt(query, context)
        
        # Generate answer
        answer = self.llm.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return answer.strip()
    
    def query(
        self,
        query: str,
        top_k_candidates: int = 15,
        final_k: int = 5,
        return_sources: bool = True,
        temperature: float = Config.LLM_TEMPERATURE
    ) -> Dict[str, Any]:
        """
        Complete RAG query: retrieve, rerank, and generate.
        
        Args:
            query: User query
            top_k_candidates: Number of candidates from hybrid search
            final_k: Number of final chunks for context
            return_sources: Whether to return source chunks
            temperature: LLM temperature
            
        Returns:
            Dictionary with answer and metadata
        """
        # Retrieve relevant chunks
        chunks = self.retrieve(query, top_k_candidates, final_k)
        
        # Generate answer
        answer = self.generate_answer(query, chunks, temperature=temperature)
        
        # Prepare result
        result = {
            "query": query,
            "answer": answer,
            "num_sources": len(chunks)
        }
        
        if return_sources:
            result["sources"] = chunks
        
        return result
    
    def batch_query(
        self,
        queries: List[str],
        top_k_candidates: int = 15,
        final_k: int = 5,
        show_progress: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Process multiple queries in batch.
        
        Args:
            queries: List of queries
            top_k_candidates: Number of candidates per query
            final_k: Number of final chunks per query
            show_progress: Whether to show progress
            
        Returns:
            List of results
        """
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(queries, desc="Processing queries") if show_progress else queries
        
        for query in iterator:
            result = self.query(query, top_k_candidates, final_k, return_sources=False)
            results.append(result)
        
        return results
    
    def interactive_mode(self):
        """Run interactive query mode."""
        print("="*70)
        print("RAG System - Interactive Mode")
        print("="*70)
        print("Type your questions below. Type 'exit' or 'quit' to stop.")
        print("Type 'toggle-rerank' to enable/disable reranking.")
        print("="*70)
        
        while True:
            try:
                query = input("\nYour question: ").strip()
                
                if not query:
                    continue
                
                if query.lower() in ['exit', 'quit']:
                    print("Goodbye!")
                    break
                
                if query.lower() == 'toggle-rerank':
                    self.use_reranker = not self.use_reranker
                    status = "enabled" if self.use_reranker else "disabled"
                    print(f"✓ Reranking {status}")
                    continue
                
                print("\nProcessing query...")
                result = self.query(query)
                
                print("\n" + "="*70)
                print("Answer:")
                print("="*70)
                print(result["answer"])
                
                print("\n" + "-"*70)
                print(f"Sources used: {result['num_sources']}")
                print("-"*70)
                
                for i, source in enumerate(result.get("sources", []), 1):
                    print(f"\n[Source {i}]")
                    print(f"  Title: {source['title']}")
                    print(f"  Category: {source['category']}")
                    if self.use_reranker and 'reranker_score' in source:
                        print(f"  Reranker Score: {source['reranker_score']:.4f}")
                    elif 'hybrid_score' in source:
                        print(f"  Hybrid Score: {source['hybrid_score']:.4f}")
            
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("Please try again.")


if __name__ == "__main__":
    from src.dense_index import DenseIndex
    from src.bm25_index import BM25Index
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
    llm = OllamaLLM()
    
    # Test LLM connection
    if not llm.test_connection():
        print("❌ Cannot proceed without Ollama connection")
        exit(1)
    
    # Initialize RAG pipeline
    rag = RAGPipeline(hybrid_search, reranker, llm, use_reranker=True)
    
    # Test query
    test_query = "What is hybrid search in RAG?"
    print(f"\n{'='*70}")
    print(f"Test Query: {test_query}")
    print('='*70)
    
    result = rag.query(test_query)
    
    print("\nAnswer:")
    print(result["answer"])
    
    print(f"\n\nSources ({result['num_sources']}):")
    for i, source in enumerate(result["sources"], 1):
        print(f"{i}. {source['title']} (Category: {source['category']})")
