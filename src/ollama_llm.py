"""
Ollama LLM client for answer generation.
Handles communication with Ollama API for text generation.
"""

import time
import requests
from typing import Dict, Any, Optional

from src.config import Config


class OllamaLLM:
    """Client for Ollama LLM API for text generation."""
    
    def __init__(
        self,
        base_url: str = Config.OLLAMA_BASE_URL,
        model: str = Config.OLLAMA_LLM_MODEL,
        temperature: float = Config.LLM_TEMPERATURE,
        max_tokens: int = Config.LLM_MAX_TOKENS
    ):
        """
        Initialize Ollama LLM client.
        
        Args:
            base_url: Ollama server base URL
            model: LLM model name
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
        """
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.generate_url = f"{self.base_url}/api/generate"
    
    def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False
    ) -> str:
        """
        Generate text using Ollama LLM.
        
        Args:
            prompt: Input prompt
            temperature: Override default temperature
            max_tokens: Override default max tokens
            stream: Whether to stream the response
            
        Returns:
            Generated text
            
        Raises:
            RuntimeError: If generation fails
        """
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens
        
        try:
            response = requests.post(
                self.generate_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": stream,
                    "options": {
                        "temperature": temp,
                        "num_predict": max_tok
                    }
                },
                timeout=120  # Longer timeout for generation
            )
            
            if response.status_code == 200:
                if stream:
                    # Handle streaming response
                    full_response = ""
                    for line in response.iter_lines():
                        if line:
                            import json
                            data = json.loads(line)
                            if "response" in data:
                                full_response += data["response"]
                    return full_response
                else:
                    # Non-streaming response
                    data = response.json()
                    return data.get("response", "")
            else:
                error_msg = f"Ollama API error: {response.status_code} - {response.text}"
                raise RuntimeError(error_msg)
        
        except requests.exceptions.ConnectionError as e:
            error_msg = (
                f"Connection error to Ollama at {self.base_url}. "
                f"Is Ollama running? Try: ollama serve"
            )
            raise RuntimeError(error_msg) from e
        
        except Exception as e:
            error_msg = f"Generation error: {str(e)}"
            raise RuntimeError(error_msg) from e
    
    def generate_with_retry(
        self,
        prompt: str,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        **kwargs
    ) -> str:
        """
        Generate text with retry logic.
        
        Args:
            prompt: Input prompt
            max_retries: Maximum number of retries
            retry_delay: Delay between retries in seconds
            **kwargs: Additional arguments for generate()
            
        Returns:
            Generated text
        """
        for attempt in range(max_retries):
            try:
                return self.generate(prompt, **kwargs)
            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Warning: Generation failed (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    raise
    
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
            
            # Check if model is available
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            
            # Check both with and without tag
            model_available = any(
                self.model in name or self.model.split(":")[0] in name
                for name in model_names
            )
            
            if not model_available:
                print(f"❌ Model '{self.model}' not found. Available models:")
                for name in model_names:
                    print(f"   - {name}")
                print(f"\n   Run: ollama pull {self.model}")
                return False
            
            # Try a test generation
            print(f"Testing generation with model '{self.model}'...")
            test_response = self.generate("Say 'hello' in one word.", max_tokens=10)
            print(f"✅ Connection successful! Test response: {test_response.strip()}")
            return True
        
        except Exception as e:
            print(f"❌ Connection test failed: {str(e)}")
            print(f"   Make sure Ollama is running: ollama serve")
            return False
    
    def chat(
        self,
        messages: list,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        Generate response using chat format (if model supports it).
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max tokens
            
        Returns:
            Generated response
        """
        # Convert chat messages to single prompt
        prompt = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                prompt += f"System: {content}\n\n"
            elif role == "user":
                prompt += f"User: {content}\n\n"
            elif role == "assistant":
                prompt += f"Assistant: {content}\n\n"
        
        prompt += "Assistant:"
        
        return self.generate(prompt, temperature, max_tokens)


if __name__ == "__main__":
    # Test the LLM client
    llm = OllamaLLM()
    
    if llm.test_connection():
        print("\n" + "="*70)
        print("Testing text generation...")
        print("="*70)
        
        test_prompt = """You are a helpful AI assistant.
        
Question: What is retrieval-augmented generation in simple terms?

Answer:"""
        
        print(f"\nPrompt: {test_prompt}")
        print("\nGenerating response...")
        
        response = llm.generate(test_prompt, temperature=0.7, max_tokens=200)
        
        print(f"\nResponse:\n{response}")
        
        # Test chat format
        print("\n" + "="*70)
        print("Testing chat format...")
        print("="*70)
        
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "What is hybrid search?"}
        ]
        
        response = llm.chat(messages, temperature=0.7, max_tokens=150)
        print(f"\nResponse:\n{response}")
