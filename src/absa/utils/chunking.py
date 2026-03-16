"""Token chunking utilities."""
from __future__ import annotations

from typing import List


def chunk_sequence(tokens: List[int], chunk_size: int, overlap: int) -> List[List[int]]:
    """Split tokens into overlapping chunks.

    Args:
        tokens: List of token ids.
        chunk_size: Size of each chunk.
        overlap: Number of overlapping tokens between consecutive chunks.

    Returns:
        List of token id chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if not tokens:
        return []
    chunks: List[List[int]] = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk = tokens[start:end]
        chunks.append(chunk)
        if end >= len(tokens):
            break
        start = end - overlap
    return chunks
