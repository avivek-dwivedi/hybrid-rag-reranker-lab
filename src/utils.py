"""
Utility functions for the RAG system.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime


def setup_logging(
    log_file: Optional[Path] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_file: Optional path to log file
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger("rag_system")
    logger.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler if log_file provided
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(console_format)
        logger.addHandler(file_handler)
    
    return logger


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """
    Load data from JSONL file.
    
    Args:
        file_path: Path to JSONL file
        
    Returns:
        List of dictionaries
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: Path) -> None:
    """
    Save data to JSONL file.
    
    Args:
        data: List of dictionaries to save
        file_path: Path to save file
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def normalize_scores(scores: List[float]) -> List[float]:
    """
    Normalize scores to 0-1 range using min-max normalization.
    
    Args:
        scores: List of scores to normalize
        
    Returns:
        Normalized scores
    """
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    # Handle case where all scores are the same
    if max_score == min_score:
        return [1.0] * len(scores)
    
    return [(s - min_score) / (max_score - min_score) for s in scores]


def truncate_text(text: str, max_length: int = 200) -> str:
    """
    Truncate text to maximum length with ellipsis.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def get_timestamp() -> str:
    """
    Get current timestamp as string.
    
    Returns:
        Timestamp string in format YYYY-MM-DD_HH-MM-SS
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def simple_tokenize(text: str) -> List[str]:
    """
    Simple tokenization for BM25.
    Lowercase and split on whitespace and punctuation.
    
    Args:
        text: Text to tokenize
        
    Returns:
        List of tokens
    """
    import re
    # Convert to lowercase
    text = text.lower()
    # Replace punctuation with spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    # Split and filter empty strings
    tokens = [t for t in text.split() if t]
    return tokens


def format_retrieval_result(
    rank: int,
    chunk: Dict[str, Any],
    score: Optional[float] = None,
    score_name: str = "score"
) -> str:
    """
    Format a retrieval result for display.
    
    Args:
        rank: Rank of the result
        chunk: Chunk dictionary
        score: Optional score
        score_name: Name of the score type
        
    Returns:
        Formatted string
    """
    output = f"\n{'=' * 70}\n"
    output += f"Rank {rank}"
    if score is not None:
        output += f" | {score_name}: {score:.4f}"
    output += "\n"
    output += f"Doc ID: {chunk.get('doc_id', 'N/A')} | Chunk ID: {chunk.get('chunk_id', 'N/A')}\n"
    output += f"Title: {chunk.get('title', 'N/A')}\n"
    output += f"Category: {chunk.get('category', 'N/A')}\n"
    output += f"Text: {truncate_text(chunk.get('text', ''), 300)}\n"
    output += "=" * 70
    return output


def print_section_header(title: str) -> None:
    """
    Print a formatted section header.
    
    Args:
        title: Section title
    """
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print("=" * 70)
