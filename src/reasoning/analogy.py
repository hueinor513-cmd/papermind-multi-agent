"""
Analogy Reasoning Engine based on Structure-Mapping Theory (Gentner, 1983).

Implements computational analogy for cross-domain knowledge transfer:
- Structural alignment between source and target domains
- Candidate inference generation
- Systematicity preference (prefer deep relational matches)
- Pragmatic constraints (goal-directed analogy selection)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DomainRepresentation:
    """Structured representation of a knowledge domain."""
    domain_id: str
    name: str
    entities: list[str] = field(default_factory=list)
    attributes: dict[str, dict[str, Any]] = field(default_factory=dict)  # entity -> attributes
    relations: list[tuple[str, str, str]] = field(default_factory=list)  # (rel_type, arg1, arg2)
    higher_order: list[tuple[str, str, str]] = field(default_factory=list)  # Relations between relations


@dataclass
class AnalogyMapping:
    """A mapping between source and target domain elements."""
    source_domain: str
    target_domain: str
    entity_mappings: dict[str, str] = field(default_factory=dict)  # source -> target
    relation_mappings: dict[str, str] = field(default_factory=dict)
    systematicity_score: float = 0.0
    similarity_score: float = 0.0
    candidate_inferences: list[dict[str, Any]] = field(default_factory=list)


class AnalogyEngine:
    """
    Structure-Mapping Engine for computational analogy.

    Algorithm:
    1. Local Match: Find all possible element correspondences
    2. Structural Consistency: Filter for 1-to-1 mappings and parallel connectivity
    3. Systematicity: Prefer mappings that capture higher-order relational structure
    4. Candidate Inference: Transfer unmapped relations from source to target
    """

    def __init__(self):
        self.domains: dict[str, DomainRepresentation] = {}
        self._mappings_cache: dict[tuple[str, str], AnalogyMapping] = {}

    def register_domain(self, domain: DomainRepresentation) -> None:
        """Register a domain representation."""
        self.domains[domain.domain_id] = domain

    def find_analogy(
        self,
        source_id: str,
        target_id: str,
        min_systematicity: float = 0.3,
    ) -> AnalogyMapping:
        """
        Find the best structural analogy between source and target.

        Steps:
        1. Generate local matches (compatible element pairs)
        2. Build match graph with structural consistency constraints
        3. Find maximal structurally consistent mapping
        4. Score by systematicity (depth of relational match)
        5. Generate candidate inferences
        """
        source = self.domains.get(source_id)
        target = self.domains.get(target_id)

        if not source or not target:
            return AnalogyMapping(source_domain=source_id, target_domain=target_id)

        # Step 1: Local matches
        local_matches = self._find_local_matches(source, target)

        # Step 2 & 3: Structural alignment
        mapping = self._structural_alignment(source, target, local_matches)

        # Step 4: Systematicity scoring
        mapping.systematicity_score = self._compute_systematicity(source, target, mapping)

        # Step 5: Candidate inferences
        if mapping.systematicity_score >= min_systematicity:
            mapping.candidate_inferences = self._generate_inferences(source, target, mapping)

        self._mappings_cache[(source_id, target_id)] = mapping
        return mapping

    def _find_local_matches(
        self,
        source: DomainRepresentation,
        target: DomainRepresentation,
    ) -> list[tuple[str, str, float]]:
        """Find compatible element pairs between domains."""
        matches = []

        # Match entities by type compatibility
        for s_entity in source.entities:
            for t_entity in target.entities:
                compatibility = self._element_compatibility(
                    s_entity, source.attributes.get(s_entity, {}),
                    t_entity, target.attributes.get(t_entity, {}),
                )
                if compatibility > 0.2:
                    matches.append((s_entity, t_entity, compatibility))

        return matches

    def _element_compatibility(
        self,
        source_elem: str,
        source_attrs: dict[str, Any],
        target_elem: str,
        target_attrs: dict[str, Any],
    ) -> float:
        """Compute compatibility between two elements based on structural role."""
        # In SMT, elements are matched by their relational roles, not surface similarity
        # Here we use attribute overlap as a proxy
        if not source_attrs or not target_attrs:
            return 0.5  # Neutral if no attributes

        common_keys = set(source_attrs.keys()) & set(target_attrs.keys())
        total_keys = set(source_attrs.keys()) | set(target_attrs.keys())

        if not total_keys:
            return 0.5

        return len(common_keys) / len(total_keys)

    def _structural_alignment(
        self,
        source: DomainRepresentation,
        target: DomainRepresentation,
        local_matches: list[tuple[str, str, float]],
    ) -> AnalogyMapping:
        """Find maximal structurally consistent mapping."""
        mapping = AnalogyMapping(
            source_domain=source.domain_id,
            target_domain=target.domain_id,
        )

        # Greedy alignment based on relational structure
        # Prefer matches that preserve relation structure (parallel connectivity)
        used_source = set()
        used_target = set()

        # Sort by compatibility score
        sorted_matches = sorted(local_matches, key=lambda x: x[2], reverse=True)

        for s_elem, t_elem, score in sorted_matches:
            if s_elem not in used_source and t_elem not in used_target:
                # Check structural consistency
                if self._is_structurally_consistent(
                    mapping.entity_mappings, s_elem, t_elem, source, target
                ):
                    mapping.entity_mappings[s_elem] = t_elem
                    used_source.add(s_elem)
                    used_target.add(t_elem)

        # Map relations
        for rel_type, arg1, arg2 in source.relations:
            mapped_arg1 = mapping.entity_mappings.get(arg1)
            mapped_arg2 = mapping.entity_mappings.get(arg2)
            if mapped_arg1 and mapped_arg2:
                # Check if corresponding relation exists in target
                for t_rel, t_arg1, t_arg2 in target.relations:
                    if t_arg1 == mapped_arg1 and t_arg2 == mapped_arg2:
                        mapping.relation_mappings[rel_type] = t_rel
                        break

        # Compute overall similarity
        total_elements = max(len(source.entities), 1)
        mapping.similarity_score = len(mapping.entity_mappings) / total_elements

        return mapping

    def _is_structurally_consistent(
        self,
        current_mappings: dict[str, str],
        new_source: str,
        new_target: str,
        source: DomainRepresentation,
        target: DomainRepresentation,
    ) -> bool:
        """Check if adding a mapping maintains structural consistency (1-to-1 + parallel connectivity)."""
        # 1-to-1 constraint
        if new_target in current_mappings.values():
            return False

        # Parallel connectivity: if source elements are connected,
        # their mapped targets should also be connected
        for s_elem, t_elem in current_mappings.items():
            # Check if source pair is connected
            source_connected = any(
                (r, a1, a2) for r, a1, a2 in source.relations
                if (a1 == s_elem and a2 == new_source) or (a1 == new_source and a2 == s_elem)
            )
            if source_connected:
                # Target pair should also be connected
                target_connected = any(
                    (r, a1, a2) for r, a1, a2 in target.relations
                    if (a1 == t_elem and a2 == new_target) or (a1 == new_target and a2 == t_elem)
                )
                if not target_connected:
                    return False

        return True

    def _compute_systematicity(
        self,
        source: DomainRepresentation,
        target: DomainRepresentation,
        mapping: AnalogyMapping,
    ) -> float:
        """
        Compute systematicity: preference for deep, interconnected relational matches.

        Higher-order relations (relations between relations) contribute more
        to systematicity than first-order matches.
        """
        if not mapping.entity_mappings:
            return 0.0

        # First-order: matched relations
        first_order_score = len(mapping.relation_mappings) / max(len(source.relations), 1)

        # Higher-order: matched higher-order relations
        higher_order_matched = 0
        for ho_rel, ho_arg1, ho_arg2 in source.higher_order:
            if ho_arg1 in mapping.relation_mappings and ho_arg2 in mapping.relation_mappings:
                higher_order_matched += 1

        higher_order_score = higher_order_matched / max(len(source.higher_order), 1)

        # Systematicity = weighted combination (higher-order weighted more)
        return 0.4 * first_order_score + 0.6 * higher_order_score

    def _generate_inferences(
        self,
        source: DomainRepresentation,
        target: DomainRepresentation,
        mapping: AnalogyMapping,
    ) -> list[dict[str, Any]]:
        """
        Generate candidate inferences: transfer unmapped source relations to target.

        These are the "predictions" of the analogy - new hypotheses about
        the target domain based on what's known in the source domain.
        """
        inferences = []

        # Find source relations not yet mapped
        mapped_relations = set(mapping.relation_mappings.keys())
        for rel_type, arg1, arg2 in source.relations:
            if rel_type not in mapped_relations:
                mapped_arg1 = mapping.entity_mappings.get(arg1)
                mapped_arg2 = mapping.entity_mappings.get(arg2)
                if mapped_arg1 and mapped_arg2:
                    inferences.append({
                        "type": "transferred_relation",
                        "relation": rel_type,
                        "source_args": (arg1, arg2),
                        "target_args": (mapped_arg1, mapped_arg2),
                        "confidence": mapping.systematicity_score * 0.8,
                        "explanation": f"By analogy with {source.name}: "
                                      f"if {rel_type}({arg1}, {arg2}) in source, "
                                      f"then {rel_type}({mapped_arg1}, {mapped_arg2}) in target",
                    })

        return inferences

    def find_best_source_analogy(
        self,
        target_id: str,
        min_systematicity: float = 0.3,
    ) -> list[AnalogyMapping]:
        """Find the best source domain analogies for a given target."""
        target = self.domains.get(target_id)
        if not target:
            return []

        results = []
        for source_id, source in self.domains.items():
            if source_id == target_id:
                continue
            mapping = self.find_analogy(source_id, target_id, min_systematicity)
            if mapping.systematicity_score >= min_systematicity:
                results.append(mapping)

        results.sort(key=lambda m: m.systematicity_score, reverse=True)
        return results
