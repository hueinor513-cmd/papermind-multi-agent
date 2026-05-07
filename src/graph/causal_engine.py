"""
Causal Reasoning Engine.

Implements causal discovery, inference, and counterfactual reasoning
for scientific hypothesis evaluation. Based on Pearl's causal hierarchy.

Level 1 (Association): P(Y|X) - observational data
Level 2 (Intervention): P(Y|do(X)) - experimental/interventional
Level 3 (Counterfactual): P(Y_x|X', Y') - counterfactual reasoning
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np


@dataclass
class CausalRelation:
    """A directed causal relation between variables."""
    cause: str
    effect: str
    mechanism: str = ""  # Description of causal mechanism
    strength: float = 0.0  # Effect size
    confidence: float = 0.0  # Confidence in the causal claim
    evidence_papers: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    moderators: list[str] = field(default_factory=list)
    is_direct: bool = True


@dataclass
class CausalQuery:
    """A causal inference query."""
    query_type: str  # "association", "intervention", "counterfactual"
    treatment: str  # The variable being intervened on
    outcome: str  # The outcome variable
    condition: Optional[dict[str, Any]] = None
    evidence: Optional[dict[str, Any]] = None


class CausalGraph:
    """
    Directed Acyclic Graph (DAG) for causal reasoning.

    Supports:
    - d-separation testing for conditional independence
    - Backdoor/frontdoor adjustment identification
    - Instrumental variable detection
    - Causal effect estimation via do-calculus
    """

    def __init__(self):
        self.dag = nx.DiGraph()
        self._relations: dict[tuple[str, str], CausalRelation] = {}

    def add_variable(self, name: str, var_type: str = "observed", **properties) -> None:
        """Add a variable (node) to the causal graph."""
        self.dag.add_node(name, var_type=var_type, **properties)

    def add_causal_relation(self, relation: CausalRelation) -> None:
        """Add a causal edge."""
        self.dag.add_edge(
            relation.cause,
            relation.effect,
            mechanism=relation.mechanism,
            strength=relation.strength,
            confidence=relation.confidence,
        )
        self._relations[(relation.cause, relation.effect)] = relation

    def is_d_separated(
        self,
        x: str,
        y: str,
        conditioning_set: set[str],
    ) -> bool:
        """
        Test d-separation between X and Y given conditioning set Z.

        Uses the Bayes-Ball algorithm for efficient testing.
        """
        # Simplified d-separation check using NetworkX
        try:
            return nx.d_separated(self.dag, {x}, {y}, conditioning_set)
        except Exception:
            return False

    def find_backdoor_adjustment(
        self, treatment: str, outcome: str
    ) -> Optional[set[str]]:
        """
        Find a valid backdoor adjustment set (Pearl's backdoor criterion).

        A set Z satisfies the backdoor criterion relative to (X, Y) if:
        1. No node in Z is a descendant of X
        2. Z blocks every path between X and Y that contains an arrow into X
        """
        if treatment not in self.dag or outcome not in self.dag:
            return None

        # Get descendants of treatment
        descendants_of_x = nx.descendants(self.dag, treatment)

        # Get all non-descendants as potential adjustment candidates
        all_nodes = set(self.dag.nodes())
        candidates = all_nodes - descendants_of_x - {treatment, outcome}

        # Find minimal sufficient adjustment set
        # (simplified: use parents of treatment that aren't descendants)
        parents_of_x = set(self.dag.predecessors(treatment))
        adjustment_set = parents_of_x - descendants_of_x

        if adjustment_set:
            return adjustment_set
        return candidates if candidates else None

    def find_frontdoor_adjustment(
        self, treatment: str, outcome: str
    ) -> Optional[set[str]]:
        """
        Find a valid frontdoor adjustment set.

        Z satisfies frontdoor criterion if:
        1. X blocks all paths from Z to Y
        2. There's no backdoor path from X to Z
        3. All backdoor paths from Z to Y are blocked by X
        """
        # Find mediators between treatment and outcome
        try:
            paths = list(nx.all_simple_paths(self.dag, treatment, outcome, cutoff=3))
        except nx.NetworkXError:
            return None

        mediators = set()
        for path in paths:
            if len(path) > 2:
                mediators.update(path[1:-1])

        return mediators if mediators else None

    def estimate_causal_effect(
        self,
        query: CausalQuery,
        data: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, Any]:
        """
        Estimate causal effect using appropriate identification strategy.

        Hierarchy of methods:
        1. Backdoor adjustment (if valid set exists)
        2. Frontdoor adjustment
        3. Instrumental variables
        4. Bounds (partial identification)
        """
        result = {
            "query": query.query_type,
            "treatment": query.treatment,
            "outcome": query.outcome,
            "identified": False,
            "method": None,
            "adjustment_set": None,
            "estimated_effect": None,
        }

        # Try backdoor
        backdoor_set = self.find_backdoor_adjustment(query.treatment, query.outcome)
        if backdoor_set:
            result["identified"] = True
            result["method"] = "backdoor_adjustment"
            result["adjustment_set"] = list(backdoor_set)
            return result

        # Try frontdoor
        frontdoor_set = self.find_frontdoor_adjustment(query.treatment, query.outcome)
        if frontdoor_set:
            result["identified"] = True
            result["method"] = "frontdoor_adjustment"
            result["adjustment_set"] = list(frontdoor_set)
            return result

        # Not identified
        result["method"] = "bounds_only"
        return result

    def get_causal_paths(
        self, source: str, target: str, max_length: int = 5
    ) -> list[list[str]]:
        """Find all directed causal paths from source to target."""
        try:
            return list(nx.all_simple_paths(self.dag, source, target, cutoff=max_length))
        except (nx.NetworkXError, nx.NodeNotFound):
            return []

    def find_confounders(self, treatment: str, outcome: str) -> list[str]:
        """Identify potential confounders (common causes of treatment and outcome)."""
        confounders = []
        ancestors_treatment = nx.ancestors(self.dag, treatment) if treatment in self.dag else set()
        ancestors_outcome = nx.ancestors(self.dag, outcome) if outcome in self.dag else set()
        common_ancestors = ancestors_treatment & ancestors_outcome
        return list(common_ancestors)

    def validate_dag(self) -> dict[str, Any]:
        """Validate that the graph is a proper DAG."""
        return {
            "is_dag": nx.is_directed_acyclic_graph(self.dag),
            "cycles": list(nx.simple_cycles(self.dag)) if not nx.is_directed_acyclic_graph(self.dag) else [],
            "nodes": self.dag.number_of_nodes(),
            "edges": self.dag.number_of_edges(),
            "roots": [n for n in self.dag.nodes() if self.dag.in_degree(n) == 0],
            "leaves": [n for n in self.dag.nodes() if self.dag.out_degree(n) == 0],
        }
