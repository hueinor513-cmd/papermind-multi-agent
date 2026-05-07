"""Data models for extracted entities and relations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ScientificEntity:
    """An entity extracted from academic literature."""
    entity_id: str
    text: str
    entity_type: str  # CONCEPT, METHOD, DATASET, METRIC, TOOL, etc.
    normalized_form: str = ""  # Canonical name
    discipline: str = ""
    definition: str = ""
    source_papers: list[str] = field(default_factory=list)
    confidence: float = 0.0
    embedding: Optional[list[float]] = None
    aliases: list[str] = field(default_factory=list)


@dataclass
class Relation:
    """A relation between two entities."""
    relation_id: str
    source_entity: str  # Entity ID
    target_entity: str  # Entity ID
    relation_type: str  # CAUSES, ENABLES, PART_OF, etc.
    description: str = ""
    evidence_text: str = ""
    source_paper: str = ""
    confidence: float = 0.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArgumentComponent:
    """A component of an argumentative structure."""
    component_id: str
    text: str
    role: str  # CLAIM, EVIDENCE, WARRANT, BACKING, QUALIFIER, REBUTTAL
    parent_claim: Optional[str] = None  # For evidence linked to claims
    source_paper: str = ""
    section: str = ""  # Which section it was found in
    confidence: float = 0.0
    supporting_entities: list[str] = field(default_factory=list)


@dataclass
class KnowledgeTriple:
    """A subject-predicate-object triple for knowledge graph."""
    subject: ScientificEntity
    predicate: str
    object: ScientificEntity
    provenance: list[str] = field(default_factory=list)  # Paper IDs
    confidence: float = 0.0
    temporal_scope: Optional[str] = None  # When is this knowledge valid?
