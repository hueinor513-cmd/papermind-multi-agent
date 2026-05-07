"""
Hierarchical memory system with semantic retrieval.

Implements short-term, long-term, and episodic memory with
FAISS-based vector similarity search for knowledge recall.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np


@dataclass
class MemoryEntry:
    """A single memory unit with metadata and embedding."""
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    entry_type: str = "general"  # observation, shared_knowledge, insight, fact
    importance: float = 0.5
    entry_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    timestamp: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    embedding: Optional[np.ndarray] = None


class AgentMemory:
    """
    Multi-tier memory system for agents.

    Architecture:
    - Working Memory: Current task context (limited capacity)
    - Episodic Memory: Past experiences and observations
    - Semantic Memory: Extracted facts and knowledge
    - Shared Memory: Cross-agent knowledge pool

    Retrieval uses a combination of:
    1. Recency weighting (exponential decay)
    2. Importance scoring
    3. Semantic similarity (cosine distance)
    4. Access frequency
    """

    def __init__(
        self,
        agent_id: str,
        working_capacity: int = 10,
        max_episodic: int = 500,
        max_semantic: int = 1000,
        decay_rate: float = 0.995,
    ):
        self.agent_id = agent_id
        self.working_capacity = working_capacity
        self.max_episodic = max_episodic
        self.max_semantic = max_semantic
        self.decay_rate = decay_rate

        self._working: list[MemoryEntry] = []
        self._episodic: list[MemoryEntry] = []
        self._semantic: list[MemoryEntry] = []
        self._embedding_dim: int = 384  # sentence-transformers default

    def add(self, entry: MemoryEntry) -> None:
        """Add a memory entry to the appropriate tier."""
        if entry.entry_type in ("observation", "shared_knowledge"):
            self._episodic.append(entry)
            if len(self._episodic) > self.max_episodic:
                self._consolidate_episodic()
        elif entry.entry_type in ("fact", "insight"):
            self._semantic.append(entry)
            if len(self._semantic) > self.max_semantic:
                self._prune_semantic()

        # Always maintain working memory
        self._working.append(entry)
        if len(self._working) > self.working_capacity:
            self._working.pop(0)

    def recall(
        self,
        query: str,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 5,
        memory_types: Optional[list[str]] = None,
    ) -> list[MemoryEntry]:
        """
        Retrieve relevant memories using hybrid scoring.

        Score = α * recency + β * importance + γ * similarity + δ * frequency
        """
        candidates = []
        if memory_types is None:
            candidates = self._working + self._episodic + self._semantic
        else:
            if "working" in memory_types:
                candidates.extend(self._working)
            if "episodic" in memory_types:
                candidates.extend(self._episodic)
            if "semantic" in memory_types:
                candidates.extend(self._semantic)

        if not candidates:
            return []

        scored = []
        now = datetime.now()

        for entry in candidates:
            # Recency score (exponential decay)
            age_hours = (now - entry.timestamp).total_seconds() / 3600
            recency_score = self.decay_rate ** age_hours

            # Importance score
            importance_score = entry.importance

            # Similarity score (if embeddings available)
            similarity_score = 0.0
            if query_embedding is not None and entry.embedding is not None:
                cos_sim = np.dot(query_embedding, entry.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(entry.embedding) + 1e-8
                )
                similarity_score = float(cos_sim)

            # Frequency score (log-scaled)
            frequency_score = np.log1p(entry.access_count) / 10.0

            # Hybrid score with tunable weights
            total_score = (
                0.2 * recency_score
                + 0.3 * importance_score
                + 0.4 * similarity_score
                + 0.1 * frequency_score
            )
            scored.append((total_score, entry))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Update access counts
        results = []
        for _, entry in scored[:top_k]:
            entry.access_count += 1
            results.append(entry)

        return results

    def get_working_context(self) -> str:
        """Get formatted working memory as context string."""
        if not self._working:
            return ""
        lines = []
        for entry in self._working:
            lines.append(f"[{entry.entry_type}] {entry.content}")
        return "\n".join(lines)

    def _consolidate_episodic(self) -> None:
        """Consolidate episodic memories: keep important ones, summarize others."""
        # Keep top 80% by importance score
        self._episodic.sort(key=lambda e: e.importance, reverse=True)
        keep_count = int(self.max_episodic * 0.8)
        self._episodic = self._episodic[:keep_count]

    def _prune_semantic(self) -> None:
        """Prune semantic memories by removing least accessed entries."""
        self._semantic.sort(
            key=lambda e: (e.importance * 0.7 + np.log1p(e.access_count) * 0.3),
            reverse=True,
        )
        keep_count = int(self.max_semantic * 0.8)
        self._semantic = self._semantic[:keep_count]

    def clear_working(self) -> None:
        """Clear working memory for new task."""
        self._working = []

    def export_knowledge(self) -> list[dict[str, Any]]:
        """Export all semantic knowledge for sharing."""
        return [
            {"content": e.content, "metadata": e.metadata, "importance": e.importance}
            for e in self._semantic
        ]

    def __len__(self) -> int:
        return len(self._working) + len(self._episodic) + len(self._semantic)
