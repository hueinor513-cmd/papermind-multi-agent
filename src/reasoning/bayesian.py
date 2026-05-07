"""
Bayesian Reasoning Engine for hypothesis evaluation.

Implements:
- Bayesian belief networks for hypothesis probability estimation
- Jeffrey conditioning for uncertain evidence
- Bayesian model comparison (BIC/AIC/Bayes Factor)
- Sequential belief updating with evidence streams
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class BayesianHypothesis:
    """A hypothesis with Bayesian probability tracking."""
    hypothesis_id: str
    statement: str
    prior: float = 0.5  # P(H) before evidence
    posterior: float = 0.5  # P(H|E) after evidence
    evidence_history: list[dict[str, Any]] = field(default_factory=list)
    likelihood_ratios: list[float] = field(default_factory=list)


@dataclass
class Evidence:
    """A piece of evidence for Bayesian updating."""
    evidence_id: str
    description: str
    source: str  # Paper ID or agent ID
    reliability: float = 0.9  # Source reliability
    relevance: float = 0.8  # Relevance to hypothesis
    direction: str = "supporting"  # supporting, opposing, neutral
    strength: float = 0.5  # 0-1 scale


class BayesianEngine:
    """
    Bayesian reasoning engine for scientific hypothesis evaluation.

    Features:
    - Multi-hypothesis tracking with normalization
    - Sequential evidence incorporation
    - Jeffrey conditioning for soft/uncertain evidence
    - Sensitivity analysis (how much would conclusions change?)
    - Bayes Factor computation for model comparison
    """

    def __init__(self, normalization: bool = True):
        self.hypotheses: dict[str, BayesianHypothesis] = {}
        self.normalization = normalization
        self._evidence_log: list[Evidence] = []

    def add_hypothesis(self, hypothesis: BayesianHypothesis) -> None:
        """Register a hypothesis for tracking."""
        self.hypotheses[hypothesis.hypothesis_id] = hypothesis

    def update_with_evidence(
        self,
        hypothesis_id: str,
        evidence: Evidence,
    ) -> float:
        """
        Update hypothesis probability using Bayes' theorem.

        P(H|E) = P(E|H) * P(H) / P(E)

        Where:
        - P(E|H) = likelihood (how expected is evidence if H is true)
        - P(H) = prior (current belief before this evidence)
        - P(E) = marginal likelihood (normalizing constant)
        """
        if hypothesis_id not in self.hypotheses:
            raise ValueError(f"Unknown hypothesis: {hypothesis_id}")

        h = self.hypotheses[hypothesis_id]
        self._evidence_log.append(evidence)

        # Compute likelihood ratio: P(E|H) / P(E|~H)
        likelihood_ratio = self._compute_likelihood_ratio(evidence)
        h.likelihood_ratios.append(likelihood_ratio)

        # Bayesian update
        prior_odds = h.posterior / (1 - h.posterior + 1e-10)
        posterior_odds = prior_odds * likelihood_ratio
        h.posterior = posterior_odds / (1 + posterior_odds)

        # Clamp to avoid extreme values
        h.posterior = np.clip(h.posterior, 0.01, 0.99)

        # Record evidence
        h.evidence_history.append({
            "evidence_id": evidence.evidence_id,
            "likelihood_ratio": likelihood_ratio,
            "posterior_after": h.posterior,
        })

        # Normalize across competing hypotheses if enabled
        if self.normalization:
            self._normalize_posteriors()

        return h.posterior

    def _compute_likelihood_ratio(self, evidence: Evidence) -> float:
        """
        Compute likelihood ratio from evidence properties.

        LR = P(E|H) / P(E|~H)

        Factors:
        - Evidence strength (effect size, sample size)
        - Source reliability (journal impact, methodology quality)
        - Relevance to hypothesis
        - Direction (supporting vs opposing)
        """
        base_lr = 1.0

        # Direction factor
        if evidence.direction == "supporting":
            base_lr = 1.0 + evidence.strength * 4  # Max LR of 5 for strong evidence
        elif evidence.direction == "opposing":
            base_lr = 1.0 / (1.0 + evidence.strength * 4)  # Inverse for opposing
        else:
            base_lr = 1.0  # Neutral evidence doesn't change belief

        # Adjust for reliability
        # Unreliable evidence has LR closer to 1 (less informative)
        reliability_adj = evidence.reliability
        base_lr = 1.0 + (base_lr - 1.0) * reliability_adj

        # Adjust for relevance
        relevance_adj = evidence.relevance
        base_lr = 1.0 + (base_lr - 1.0) * relevance_adj

        return max(base_lr, 0.01)  # Avoid zero or negative

    def _normalize_posteriors(self) -> None:
        """Normalize posteriors across competing hypotheses to sum to <= 1."""
        total = sum(h.posterior for h in self.hypotheses.values())
        if total > 1.0:
            for h in self.hypotheses.values():
                h.posterior /= total

    def jeffrey_conditioning(
        self,
        hypothesis_id: str,
        evidence_probability: float,
        likelihood_given_evidence: float,
        likelihood_given_not_evidence: float,
    ) -> float:
        """
        Jeffrey conditioning for uncertain/soft evidence.

        P_new(H) = P(H|E) * P_new(E) + P(H|~E) * P_new(~E)

        Used when evidence itself is uncertain (e.g., noisy measurement).
        """
        if hypothesis_id not in self.hypotheses:
            raise ValueError(f"Unknown hypothesis: {hypothesis_id}")

        h = self.hypotheses[hypothesis_id]
        prior = h.posterior

        # P(H|E) via standard Bayes
        p_h_given_e = (likelihood_given_evidence * prior) / (
            likelihood_given_evidence * prior +
            (1 - likelihood_given_evidence) * (1 - prior)
        )

        # P(H|~E) via standard Bayes
        p_h_given_not_e = (likelihood_given_not_evidence * prior) / (
            likelihood_given_not_evidence * prior +
            (1 - likelihood_given_not_evidence) * (1 - prior)
        )

        # Jeffrey's rule
        new_posterior = (
            p_h_given_e * evidence_probability +
            p_h_given_not_e * (1 - evidence_probability)
        )

        h.posterior = np.clip(new_posterior, 0.01, 0.99)
        return h.posterior

    def compute_bayes_factor(
        self, hypothesis_1: str, hypothesis_2: str
    ) -> float:
        """
        Compute Bayes Factor: BF = P(E|H1) / P(E|H2).

        Interpretation:
        - BF > 100: Decisive evidence for H1
        - BF > 10: Strong evidence for H1
        - BF > 3: Moderate evidence for H1
        - 1/3 < BF < 3: Inconclusive
        - BF < 1/3: Evidence against H1
        """
        h1 = self.hypotheses.get(hypothesis_1)
        h2 = self.hypotheses.get(hypothesis_2)

        if not h1 or not h2:
            return 1.0

        # Compute from cumulative likelihood ratios
        lr1 = np.prod(h1.likelihood_ratios) if h1.likelihood_ratios else 1.0
        lr2 = np.prod(h2.likelihood_ratios) if h2.likelihood_ratios else 1.0

        return lr1 / (lr2 + 1e-10)

    def sensitivity_analysis(
        self, hypothesis_id: str, evidence_index: int
    ) -> dict[str, float]:
        """
        Analyze how sensitive the posterior is to a specific piece of evidence.

        Returns what the posterior would be without that evidence.
        """
        h = self.hypotheses.get(hypothesis_id)
        if not h or evidence_index >= len(h.likelihood_ratios):
            return {}

        # Recompute without the specified evidence
        all_lrs = h.likelihood_ratios.copy()
        removed_lr = all_lrs.pop(evidence_index)

        # Rebuild from prior
        odds = h.prior / (1 - h.prior + 1e-10)
        for lr in all_lrs:
            odds *= lr
        posterior_without = odds / (1 + odds)

        return {
            "current_posterior": h.posterior,
            "posterior_without_evidence": np.clip(posterior_without, 0.01, 0.99),
            "evidence_impact": abs(h.posterior - posterior_without),
            "removed_likelihood_ratio": removed_lr,
        }

    def get_rankings(self) -> list[tuple[str, float]]:
        """Get hypotheses ranked by posterior probability."""
        rankings = [
            (h_id, h.posterior) for h_id, h in self.hypotheses.items()
        ]
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings
