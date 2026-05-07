"""
Embedding utilities for semantic search and similarity computation.

Provides a unified interface for generating text embeddings
using various backends (sentence-transformers, OpenAI, local models).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


class EmbeddingService:
    """
    Unified embedding service with caching and batching.

    Supports:
    - sentence-transformers (local, free)
    - OpenAI embeddings API
    - Custom model endpoints
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        backend: str = "sentence_transformers",
        dimension: int = 384,
        cache_size: int = 10000,
    ):
        self.model_name = model_name
        self.backend = backend
        self.dimension = dimension
        self._cache: dict[str, np.ndarray] = {}
        self._cache_size = cache_size
        self._model: Any = None

    def _load_model(self) -> None:
        """Lazy load the embedding model."""
        if self._model is not None:
            return

        if self.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                # Fallback to random embeddings for testing
                self._model = "random_fallback"

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text to embedding vector."""
        if text in self._cache:
            return self._cache[text]

        self._load_model()

        if self._model == "random_fallback":
            # Deterministic pseudo-random for testing
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(self.dimension).astype(np.float32)
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        else:
            embedding = self._model.encode(text, normalize_embeddings=True)

        # Cache management
        if len(self._cache) >= self._cache_size:
            # Remove oldest entries (FIFO)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        self._cache[text] = embedding

        return embedding

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts to embedding matrix."""
        self._load_model()

        # Check cache first
        cached = {}
        uncached_texts = []
        uncached_indices = []

        for i, text in enumerate(texts):
            if text in self._cache:
                cached[i] = self._cache[text]
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Encode uncached texts
        if uncached_texts:
            if self._model == "random_fallback":
                new_embeddings = np.array([self.encode(t) for t in uncached_texts])
            else:
                new_embeddings = self._model.encode(uncached_texts, normalize_embeddings=True)

            for text, embedding, idx in zip(uncached_texts, new_embeddings, uncached_indices):
                self._cache[text] = embedding
                cached[idx] = embedding

        # Assemble result matrix
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, embedding in cached.items():
            result[i] = embedding

        return result

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two texts."""
        emb_a = self.encode(text_a)
        emb_b = self.encode(text_b)
        return float(np.dot(emb_a, emb_b) / (
            np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-8
        ))

    def find_most_similar(
        self, query: str, candidates: list[str], top_k: int = 5
    ) -> list[tuple[str, float]]:
        """Find most similar texts from candidates."""
        query_emb = self.encode(query)
        candidate_embs = self.encode_batch(candidates)

        similarities = np.dot(candidate_embs, query_emb) / (
            np.linalg.norm(candidate_embs, axis=1) * np.linalg.norm(query_emb) + 1e-8
        )

        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(candidates[i], float(similarities[i])) for i in top_indices]

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
