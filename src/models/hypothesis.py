"""Data models for scientific hypotheses."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class Hypothesis:
    """A generated scientific hypothesis with full metadata."""
    hypothesis_id: str
    statement: str
    if_clause: str = ""  # Condition/treatment
    then_clause: str = ""  # Expected outcome
    because_clause: str = ""  # Theoretical mechanism
    boundary_conditions: list[str] = field(default_factory=list)

    # Evaluation scores
    posterior_probability: float = 0.5
    novelty_score: float = 0.0
    falsifiability_score: float = 0.0
    feasibility_score: float = 0.0
    composite_score: float = 0.0

    # Evidence
    supporting_evidence: list[EvidenceItem] = field(default_factory=list)
    opposing_evidence: list[EvidenceItem] = field(default_factory=list)
    related_papers: list[str] = field(default_factory=list)

    # Source
    source_domains: list[str] = field(default_factory=list)
    generation_method: str = ""  # abduction, analogy, synthesis
    generated_at: datetime = field(default_factory=datetime.now)
    generating_agents: list[str] = field(default_factory=list)

    # Predictions
    testable_predictions: list[str] = field(default_factory=list)
    required_experiments: list[str] = field(default_factory=list)


@dataclass
class EvidenceItem:
    """A piece of evidence for or against a hypothesis."""
    evidence_id: str
    description: str
    source_paper: str = ""
    evidence_type: str = "empirical"  # empirical, theoretical, analogical
    strength: float = 0.5  # 0-1
    reliability: float = 0.5  # 0-1
    direction: str = "supporting"  # supporting, opposing, neutral


@dataclass
class ResearchGap:
    """An identified gap in the research landscape."""
    gap_id: str
    description: str
    domains_involved: list[str] = field(default_factory=list)
    evidence_of_gap: list[str] = field(default_factory=list)
    potential_impact: float = 0.0
    difficulty_estimate: float = 0.0
    suggested_approaches: list[str] = field(default_factory=list)
    related_hypotheses: list[str] = field(default_factory=list)
