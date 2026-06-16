"""
Ollama embeddings client.
Handles text embedding using Ollama's embedding API.
"""

import time
import requests
from typing import List, Optional
from tqdm import tqdm

from src.config import Config


class OllamaEmbeddings:
    """Client for Ollama embeddings API."""
    
    def __init__(
        self,
        base_url: str = Config.OLLAMA_BASE_URL,
        model: str = Config.OLLAMA_EMBED_MODEL,
        max_retries: int = Config.EMBED_MAX_RETRIES,
        retry_delay: float = Config.EMBED_RETRY_DELAY
    ):
        """
        Initialize Ollama embeddings client.
        
        Args:
            base_url: Ollama server base URL
            model: Embedding model name
            max_retries: Maximum number of retries on failure
            retry_delay: Delay between retries in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.embed_url = f"{self.base_url}/api/embeddings"
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats
            
        Raises:
            RuntimeError: If embedding fails after retries
        """
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.embed_url,
                    json={
                        "model": self.model,
                        "prompt": text
                    },
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return data["embedding"]
                else:
                    error_msg = f"Ollama API error: {response.status_code} - {response.text}"
                    if attempt < self.max_retries - 1:
                        print(f"Warning: {error_msg}. Retrying...")
                        time.sleep(self.retry_delay)
                    else:
                        raise RuntimeError(error_msg)
            
            except requests.exceptions.ConnectionError as e:
                error_msg = (
                    f"Connection error to Ollama at {self.base_url}. "
                    f"Is Ollama running? Try: ollama serve"
                )
                if attempt < self.max_retries - 1:
                    print(f"Warning: {error_msg}. Retrying in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                else:
                    raise RuntimeError(error_msg) from e
            
            except Exception as e:
                error_msg = f"Embedding error: {str(e)}"
                if attempt < self.max_retries - 1:
                    print(f"Warning: {error_msg}. Retrying...")
                    time.sleep(self.retry_delay)
                else:
                    raise RuntimeError(error_msg) from e
        
        raise RuntimeError("Max retries exceeded for embedding")
    
    def batch_embed_texts(
        self,
        texts: List[str],
        batch_size: int = Config.EMBED_BATCH_SIZE,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Get embeddings for multiple texts with batching.
        
        Note: Ollama's embeddings API processes one text at a time,
        but we batch the requests to show progress.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch (for progress)
            show_progress: Whether to show progress bar
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        # Create progress bar if requested
        iterator = tqdm(texts, desc="Embedding texts") if show_progress else texts
        
        for text in iterator:
            embedding = self.get_embedding(text)
            embeddings.append(embedding)
        
        return embeddings
    
    def test_connection(self) -> bool:
        """
        Test if Ollama is accessible and model is available.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Check if Ollama is running
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                print(f"❌ Ollama server not accessible at {self.base_url}")
                return False
            
            # Check if embedding model is available
            models = response.json().get("models", [])
            model_names = [m.get("name", "").split(":")[0] for m in models]
            
            if self.model.split(":")[0] not in model_names:
                print(f"❌ Model '{self.model}' not found. Available models: {model_names}")
                print(f"   Run: ollama pull {self.model}")
                return False
            
            # Try a test embedding
            print(f"Testing embedding with model '{self.model}'...")
            test_embedding = self.get_embedding("test")
            print(f"✅ Connection successful! Embedding dimension: {len(test_embedding)}")
            return True
        
        except Exception as e:
            print(f"❌ Connection test failed: {str(e)}")
            print(f"   Make sure Ollama is running: ollama serve")
            return False


if __name__ == "__main__":
    # Test the embeddings client
    embeddings = OllamaEmbeddings()
    
    if embeddings.test_connection():
        print("\nTesting batch embedding...")
        test_texts = [
            "What is retrieval-augmented generation?",
            "How does vector search work?",
            "Explain semantic similarity."
        ]
        
        results = embeddings.batch_embed_texts(test_texts, show_progress=True)
        print(f"\nGenerated {len(results)} embeddings")
        print(f"Embedding dimension: {len(results[0])}")
