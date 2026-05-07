"""Data models for academic papers and related entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional


@dataclass
class Author:
    """Academic author representation."""
    name: str
    affiliation: str = ""
    orcid: Optional[str] = None
    h_index: Optional[int] = None
    scholar_id: Optional[str] = None


@dataclass
class Paper:
    """Structured representation of an academic paper."""
    paper_id: str
    title: str
    abstract: str = ""
    authors: list[Author] = field(default_factory=list)
    year: Optional[int] = None
    venue: str = ""  # Journal or conference
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    url: Optional[str] = None

    # Content
    keywords: list[str] = field(default_factory=list)
    disciplines: list[str] = field(default_factory=list)
    methodology: str = ""
    conclusions: list[str] = field(default_factory=list)

    # Citations
    citation_count: int = 0
    references: list[str] = field(default_factory=list)  # Paper IDs
    cited_by: list[str] = field(default_factory=list)  # Paper IDs

    # Metadata
    relevance_score: float = 0.0
    semantic_embedding: Optional[list[float]] = None

    # Extracted knowledge
    entities: list[dict[str, Any]] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SearchQuery:
    """Structured search query for paper retrieval."""
    raw_query: str
    expanded_queries: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    disciplines: list[str] = field(default_factory=list)
    year_range: Optional[tuple[int, int]] = None
    venues: list[str] = field(default_factory=list)
    max_results: int = 50
    min_citations: int = 0


@dataclass
class SearchResult:
    """Results from a paper search operation."""
    query: SearchQuery
    papers: list[Paper] = field(default_factory=list)
    total_found: int = 0
    sources_queried: list[str] = field(default_factory=list)
    execution_time_ms: float = 0.0
