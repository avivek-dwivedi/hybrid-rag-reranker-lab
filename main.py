"""
Command-line interface for the RAG system.
"""

import sys
import argparse
from pathlib import Path

from src.config import Config
from src.synthetic_data import SyntheticDataGenerator
from src.chunking import DocumentChunker
from src.dense_index import DenseIndex
from src.bm25_index import BM25Index
from src.embeddings import OllamaEmbeddings
from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.ollama_llm import OllamaLLM
from src.rag_pipeline import RAGPipeline
from src.evaluation import RAGEvaluator
from src.utils import print_section_header, format_retrieval_result


def command_generate_data(args):
    """Generate synthetic data."""
    print_section_header("Generating Synthetic Data")
    
    generator = SyntheticDataGenerator()
    generator.generate_and_save(num_docs=args.num_docs, num_queries=args.num_queries)


def command_chunk(args):
    """Chunk documents."""
    print_section_header("Chunking Documents")
    
    chunker = DocumentChunker(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )
    chunker.chunk_and_save()


def command_build_indexes(args):
    """Build dense and sparse indexes."""
    print_section_header("Building Indexes")
    
    # Test Ollama connection first
    embeddings_client = OllamaEmbeddings()
    if not embeddings_client.test_connection():
        print("\n❌ Cannot build indexes without Ollama connection.")
        print("   Make sure Ollama is running: ollama serve")
        print(f"   Make sure model is pulled: ollama pull {Config.OLLAMA_EMBED_MODEL}")
        sys.exit(1)
    
    # Build dense index
    print("\n" + "="*70)
    print("Building Dense Index (Qdrant)")
    print("="*70)
    dense_index = DenseIndex(embeddings_client)
    dense_index.build_and_save()
    
    # Build BM25 index
    print("\n" + "="*70)
    print("Building BM25 Index")
    print("="*70)
    bm25_index = BM25Index()
    bm25_index.build_and_save()
    
    print("\n✅ All indexes built successfully!")


def command_ask(args):
    """Ask a question using the RAG system."""
    print_section_header(f"Query: {args.query}")
    
    # Load indexes
    print("Loading indexes and models...")
    embeddings_client = OllamaEmbeddings()
    
    dense_index = DenseIndex(embeddings_client)
    try:
        dense_index.load_index()
    except FileNotFoundError:
        print("❌ Dense index not found. Run: python main.py build-indexes")
        sys.exit(1)
    
    bm25_index = BM25Index()
    try:
        bm25_index.load_index()
    except FileNotFoundError:
        print("❌ BM25 index not found. Run: python main.py build-indexes")
        sys.exit(1)
    
    # Initialize hybrid search
    hybrid_search = HybridSearch(dense_index, bm25_index)
    
    # Show intermediate results if verbose
    if args.verbose:
        print("\n" + "="*70)
        print("DENSE RETRIEVAL RESULTS")
        print("="*70)
        dense_results = dense_index.search(args.query, top_k=5)
        for chunk, score, rank in dense_results:
            print(format_retrieval_result(rank, chunk, score, "dense_score"))
        
        print("\n" + "="*70)
        print("BM25 RETRIEVAL RESULTS")
        print("="*70)
        bm25_results = bm25_index.search(args.query, top_k=5)
        for chunk, score, rank in bm25_results:
            print(format_retrieval_result(rank, chunk, score, "bm25_score"))
        
        print("\n" + "="*70)
        print("HYBRID SEARCH RESULTS")
        print("="*70)
        hybrid_results = hybrid_search.search(args.query, final_k=10)
        for rank, chunk in enumerate(hybrid_results, 1):
            print(format_retrieval_result(rank, chunk, chunk.get("hybrid_score"), "hybrid_score"))
    
    # Load reranker if requested
    reranker = None
    if args.use_reranker:
        print("Loading reranker...")
        reranker = Reranker()
    
    # Initialize LLM
    print("Initializing LLM...")
    llm = OllamaLLM()
    if not llm.test_connection():
        print("\n❌ Cannot proceed without Ollama LLM connection.")
        sys.exit(1)
    
    # Initialize RAG pipeline
    rag = RAGPipeline(
        hybrid_search=hybrid_search,
        reranker=reranker,
        llm=llm,
        use_reranker=args.use_reranker
    )
    
    # Process query
    print("\nProcessing query...")
    result = rag.query(
        args.query,
        top_k_candidates=15,
        final_k=5,
        return_sources=True
    )
    
    # Display results
    print("\n" + "="*70)
    print("FINAL ANSWER")
    print("="*70)
    print(result["answer"])
    
    print("\n" + "="*70)
    print(f"SOURCES ({result['num_sources']})")
    print("="*70)
    
    for i, source in enumerate(result["sources"], 1):
        print(f"\n[Source {i}]")
        print(f"  Doc ID: {source['doc_id']}")
        print(f"  Title: {source['title']}")
        print(f"  Category: {source['category']}")
        if args.use_reranker and 'reranker_score' in source:
            print(f"  Reranker Score: {source['reranker_score']:.4f}")
        if 'hybrid_score' in source:
            print(f"  Hybrid Score: {source['hybrid_score']:.4f}")
        if args.verbose:
            print(f"  Text Preview: {source['text'][:200]}...")


def command_eval(args):
    """Run evaluation."""
    print_section_header("Running RAG Evaluation")
    
    # Load indexes
    print("Loading indexes and models...")
    embeddings_client = OllamaEmbeddings()
    
    dense_index = DenseIndex(embeddings_client)
    dense_index.load_index()
    
    bm25_index = BM25Index()
    bm25_index.load_index()
    
    # Initialize components
    hybrid_search = HybridSearch(dense_index, bm25_index)
    
    reranker = None
    if args.use_reranker:
        print("Loading reranker...")
        reranker = Reranker()
    
    # Initialize evaluator
    evaluator = RAGEvaluator(dense_index, bm25_index, hybrid_search, reranker)
    
    # Run evaluation
    evaluator.run_full_evaluation()


def command_interactive(args):
    """Run interactive mode."""
    print_section_header("Interactive Mode")
    
    # Load everything
    print("Loading indexes and models...")
    embeddings_client = OllamaEmbeddings()
    
    dense_index = DenseIndex(embeddings_client)
    dense_index.load_index()
    
    bm25_index = BM25Index()
    bm25_index.load_index()
    
    hybrid_search = HybridSearch(dense_index, bm25_index)
    reranker = Reranker()
    llm = OllamaLLM()
    
    if not llm.test_connection():
        print("\n❌ Cannot proceed without Ollama LLM connection.")
        sys.exit(1)
    
    rag = RAGPipeline(hybrid_search, reranker, llm, use_reranker=True)
    
    # Run interactive mode
    rag.interactive_mode()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="RAG with Hybrid Search + Reranker using Ollama",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Generate data command
    parser_generate = subparsers.add_parser(
        "generate-data",
        help="Generate synthetic documents and test queries"
    )
    parser_generate.add_argument(
        "--num-docs",
        type=int,
        default=250,
        help="Number of documents to generate (default: 250)"
    )
    parser_generate.add_argument(
        "--num-queries",
        type=int,
        default=50,
        help="Number of test queries to generate (default: 50)"
    )
    parser_generate.set_defaults(func=command_generate_data)
    
    # Chunk command
    parser_chunk = subparsers.add_parser(
        "chunk",
        help="Chunk documents into smaller pieces"
    )
    parser_chunk.set_defaults(func=command_chunk)
    
    # Build indexes command
    parser_build = subparsers.add_parser(
        "build-indexes",
        help="Build dense (Qdrant) and sparse (BM25) indexes"
    )
    parser_build.set_defaults(func=command_build_indexes)
    
    # Ask command
    parser_ask = subparsers.add_parser(
        "ask",
        help="Ask a question using the RAG system"
    )
    parser_ask.add_argument(
        "query",
        type=str,
        help="Question to ask"
    )
    parser_ask.add_argument(
        "--use-reranker",
        action="store_true",
        help="Use cross-encoder reranker"
    )
    parser_ask.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show detailed retrieval results"
    )
    parser_ask.set_defaults(func=command_ask)
    
    # Eval command
    parser_eval = subparsers.add_parser(
        "eval",
        help="Run evaluation on test queries"
    )
    parser_eval.add_argument(
        "--use-reranker",
        action="store_true",
        default=True,
        help="Include reranker in evaluation (default: True)"
    )
    parser_eval.set_defaults(func=command_eval)
    
    # Interactive command
    parser_interactive = subparsers.add_parser(
        "interactive",
        help="Run interactive query mode"
    )
    parser_interactive.set_defaults(func=command_interactive)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Run command
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
