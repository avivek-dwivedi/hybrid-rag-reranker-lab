"""
Document chunking module.
Splits documents into smaller chunks with overlap for RAG retrieval.
"""

from typing import Dict, List, Any
from pathlib import Path

from src.config import Config
from src.utils import load_jsonl, save_jsonl


class DocumentChunker:
    """Chunk documents for RAG retrieval."""
    
    def __init__(
        self,
        chunk_size: int = Config.CHUNK_SIZE,
        chunk_overlap: int = Config.CHUNK_OVERLAP
    ):
        """
        Initialize document chunker.
        
        Args:
            chunk_size: Target size for each chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        Uses simple character-based chunking with sentence boundary awareness.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If this is not the last chunk, try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings (., !, ?) in the last 100 chars
                search_start = max(start, end - 100)
                last_period = text.rfind('.', search_start, end)
                last_exclaim = text.rfind('!', search_start, end)
                last_question = text.rfind('?', search_start, end)
                
                # Use the latest sentence boundary found
                sentence_end = max(last_period, last_exclaim, last_question)
                if sentence_end > start:
                    end = sentence_end + 1  # Include the punctuation
            
            # Extract chunk
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position for next chunk (with overlap)
            start = end - self.chunk_overlap
            
            # Ensure we make progress
            if start <= chunks.__len__() and end >= len(text):
                break
        
        return chunks
    
    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk a single document into multiple chunks.
        
        Args:
            document: Document dictionary with content
            
        Returns:
            List of chunk dictionaries
        """
        # Combine title and content for chunking
        full_text = f"{document['title']}\n\n{document['content']}"
        
        # Split into chunks
        text_chunks = self.chunk_text(full_text)
        
        # Create chunk dictionaries
        chunks = []
        for idx, chunk_text in enumerate(text_chunks):
            chunk = {
                "chunk_id": f"{document['doc_id']}_chunk_{idx+1}",
                "doc_id": document["doc_id"],
                "chunk_index": idx,
                "text": chunk_text,
                "title": document["title"],
                "category": document["category"],
                "metadata": document.get("metadata", {}),
                "source_type": document.get("source_type", "unknown"),
                "created_at": document.get("created_at", "")
            }
            chunks.append(chunk)
        
        return chunks
    
    def chunk_documents(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def chunk_and_save(
        self,
        input_file: Path = Config.SYNTHETIC_DOCS_FILE,
        output_file: Path = Config.CHUNKS_FILE
    ) -> List[Dict[str, Any]]:
        """
        Load documents, chunk them, and save to file.
        
        Args:
            input_file: Path to input documents file
            output_file: Path to output chunks file
            
        Returns:
            List of chunks
        """
        print(f"Loading documents from {input_file}...")
        documents = load_jsonl(input_file)
        
        print(f"Chunking {len(documents)} documents...")
        print(f"Chunk size: {self.chunk_size}, Overlap: {self.chunk_overlap}")
        
        chunks = self.chunk_documents(documents)
        
        print(f"Saving {len(chunks)} chunks to {output_file}...")
        save_jsonl(chunks, output_file)
        
        # Print statistics
        print("\n" + "="*60)
        print("Chunking Summary")
        print("="*60)
        print(f"Total Documents: {len(documents)}")
        print(f"Total Chunks: {len(chunks)}")
        print(f"Avg Chunks per Document: {len(chunks) / len(documents):.2f}")
        
        # Calculate chunk size statistics
        chunk_lengths = [len(chunk["text"]) for chunk in chunks]
        print(f"\nChunk Size Statistics:")
        print(f"  Min: {min(chunk_lengths)} chars")
        print(f"  Max: {max(chunk_lengths)} chars")
        print(f"  Avg: {sum(chunk_lengths) / len(chunk_lengths):.0f} chars")
        
        # Chunks by category
        from collections import Counter
        category_counts = Counter(chunk["category"] for chunk in chunks)
        print(f"\nChunks by Category:")
        for category, count in sorted(category_counts.items()):
            print(f"  {category}: {count}")
        
        print("="*60)
        print("✅ Chunking complete!")
        
        return chunks


if __name__ == "__main__":
    chunker = DocumentChunker()
    chunker.chunk_and_save()
