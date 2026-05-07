"""
Research session management.

A session encapsulates a complete research inquiry, tracking progress,
agent interactions, and accumulated knowledge across the research lifecycle.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class SessionStatus(str, Enum):
    """Session lifecycle states."""
    CREATED = "created"
    PLANNING = "planning"
    IN_PROGRESS = "in_progress"
    SYNTHESIZING = "synthesizing"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchDepth(str, Enum):
    """Depth of research investigation."""
    QUICK = "quick"           # ~10 papers, surface-level
    STANDARD = "standard"     # ~30 papers, moderate depth
    COMPREHENSIVE = "comprehensive"  # ~100+ papers, deep analysis
    EXHAUSTIVE = "exhaustive"       # Full literature sweep


@dataclass
class ResearchSession:
    """
    Encapsulates a complete research session.

    Tracks the research topic, involved disciplines,
    accumulated findings, and agent coordination state.
    """
    topic: str
    disciplines: list[str] = field(default_factory=list)
    depth: ResearchDepth = ResearchDepth.STANDARD
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: SessionStatus = SessionStatus.CREATED
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    # Research constraints
    time_range: Optional[tuple[int, int]] = None  # (start_year, end_year)
    language_filter: list[str] = field(default_factory=lambda: ["en", "zh"])
    max_papers: int = 50
    focus_keywords: list[str] = field(default_factory=list)
    exclude_keywords: list[str] = field(default_factory=list)

    # Accumulated results
    papers_found: list[dict[str, Any]] = field(default_factory=list)
    extracted_knowledge: list[dict[str, Any]] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    methodology_recommendations: list[dict[str, Any]] = field(default_factory=list)
    synthesis_report: str = ""
    knowledge_graph_snapshot: Optional[dict[str, Any]] = None

    # Agent interaction log
    agent_interactions: list[dict[str, Any]] = field(default_factory=list)
    total_tokens_used: int = 0
    total_api_calls: int = 0

    def update_status(self, new_status: SessionStatus) -> None:
        """Update session status with timestamp."""
        self.status = new_status
        self.updated_at = datetime.now()

    def log_interaction(
        self,
        agent_id: str,
        action: str,
        details: dict[str, Any],
        tokens_used: int = 0,
    ) -> None:
        """Log an agent interaction for audit trail."""
        self.agent_interactions.append({
            "agent_id": agent_id,
            "action": action,
            "details": details,
            "tokens_used": tokens_used,
            "timestamp": datetime.now().isoformat(),
        })
        self.total_tokens_used += tokens_used
        self.total_api_calls += 1

    def add_hypothesis(
        self,
        hypothesis: str,
        evidence: list[str],
        confidence: float,
        novelty_score: float,
        source_agents: list[str],
    ) -> None:
        """Record a generated research hypothesis."""
        self.hypotheses.append({
            "hypothesis": hypothesis,
            "evidence": evidence,
            "confidence": confidence,
            "novelty_score": novelty_score,
            "source_agents": source_agents,
            "generated_at": datetime.now().isoformat(),
        })

    def get_progress_summary(self) -> dict[str, Any]:
        """Get current research progress metrics."""
        return {
            "session_id": self.session_id,
            "topic": self.topic,
            "status": self.status.value,
            "papers_found": len(self.papers_found),
            "knowledge_extracted": len(self.extracted_knowledge),
            "hypotheses_generated": len(self.hypotheses),
            "total_tokens": self.total_tokens_used,
            "total_interactions": len(self.agent_interactions),
            "elapsed_time": (datetime.now() - self.created_at).total_seconds(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize session to dictionary."""
        return {
            "session_id": self.session_id,
            "topic": self.topic,
            "disciplines": self.disciplines,
            "depth": self.depth.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "papers_found": len(self.papers_found),
            "hypotheses": self.hypotheses,
            "methodology_recommendations": self.methodology_recommendations,
            "synthesis_report": self.synthesis_report,
            "progress": self.get_progress_summary(),
        }
