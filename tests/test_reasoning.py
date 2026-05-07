"""Tests for reasoning engines (Bayesian, Analogy, Causal)."""

import pytest
import numpy as np

from src.reasoning.bayesian import BayesianEngine, BayesianHypothesis, Evidence
from src.reasoning.analogy import AnalogyEngine, DomainRepresentation
from src.graph.causal_engine import CausalGraph, CausalRelation, CausalQuery


class TestBayesianEngine:
    """Test Bayesian belief updating."""

    def test_supporting_evidence_increases_posterior(self):
        engine = BayesianEngine()
        h = BayesianHypothesis(
            hypothesis_id="h1",
            statement="X causes Y",
            prior=0.5,
            posterior=0.5,
        )
        engine.add_hypothesis(h)

        evidence = Evidence(
            evidence_id="e1",
            description="Strong experimental support",
            source="paper_001",
            direction="supporting",
            strength=0.8,
            reliability=0.9,
        )

        new_posterior = engine.update_with_evidence("h1", evidence)
        assert new_posterior > 0.5

    def test_opposing_evidence_decreases_posterior(self):
        engine = BayesianEngine()
        h = BayesianHypothesis(
            hypothesis_id="h1",
            statement="X causes Y",
            prior=0.5,
            posterior=0.5,
        )
        engine.add_hypothesis(h)

        evidence = Evidence(
            evidence_id="e1",
            description="Contradictory finding",
            source="paper_002",
            direction="opposing",
            strength=0.7,
            reliability=0.85,
        )

        new_posterior = engine.update_with_evidence("h1", evidence)
        assert new_posterior < 0.5

    def test_sequential_updating(self):
        engine = BayesianEngine()
        h = BayesianHypothesis(
            hypothesis_id="h1",
            statement="Test hypothesis",
            prior=0.5,
            posterior=0.5,
        )
        engine.add_hypothesis(h)

        # Multiple supporting evidence should increase confidence
        for i in range(3):
            engine.update_with_evidence("h1", Evidence(
                evidence_id=f"e{i}",
                description=f"Evidence {i}",
                source=f"paper_{i}",
                direction="supporting",
                strength=0.6,
                reliability=0.8,
            ))

        assert engine.hypotheses["h1"].posterior > 0.7

    def test_bayes_factor_computation(self):
        engine = BayesianEngine(normalization=False)
        h1 = BayesianHypothesis(hypothesis_id="h1", statement="H1", prior=0.5, posterior=0.5)
        h2 = BayesianHypothesis(hypothesis_id="h2", statement="H2", prior=0.5, posterior=0.5)
        engine.add_hypothesis(h1)
        engine.add_hypothesis(h2)

        # Give more evidence to h1
        engine.update_with_evidence("h1", Evidence(
            evidence_id="e1", description="Strong for H1",
            source="p1", direction="supporting", strength=0.9, reliability=0.9,
        ))

        bf = engine.compute_bayes_factor("h1", "h2")
        assert bf > 1.0  # Evidence favors H1

    def test_sensitivity_analysis(self):
        engine = BayesianEngine()
        h = BayesianHypothesis(hypothesis_id="h1", statement="Test", prior=0.5, posterior=0.5)
        engine.add_hypothesis(h)

        engine.update_with_evidence("h1", Evidence(
            evidence_id="e1", description="Critical evidence",
            source="p1", direction="supporting", strength=0.9, reliability=0.95,
        ))
        engine.update_with_evidence("h1", Evidence(
            evidence_id="e2", description="Weak evidence",
            source="p2", direction="supporting", strength=0.3, reliability=0.5,
        ))

        analysis = engine.sensitivity_analysis("h1", 0)
        assert "evidence_impact" in analysis
        assert analysis["evidence_impact"] > 0


class TestAnalogyEngine:
    """Test structure-mapping analogy."""

    def test_basic_analogy_detection(self):
        engine = AnalogyEngine()

        # Source: Solar system
        solar = DomainRepresentation(
            domain_id="solar",
            name="Solar System",
            entities=["sun", "planet", "gravity"],
            attributes={
                "sun": {"role": "center", "type": "star"},
                "planet": {"role": "orbiter", "type": "body"},
                "gravity": {"role": "force", "type": "interaction"},
            },
            relations=[
                ("attracts", "sun", "planet"),
                ("orbits", "planet", "sun"),
                ("mediates", "gravity", "sun"),
            ],
        )

        # Target: Atom
        atom = DomainRepresentation(
            domain_id="atom",
            name="Atom",
            entities=["nucleus", "electron", "electromagnetic_force"],
            attributes={
                "nucleus": {"role": "center", "type": "particle"},
                "electron": {"role": "orbiter", "type": "particle"},
                "electromagnetic_force": {"role": "force", "type": "interaction"},
            },
            relations=[
                ("attracts", "nucleus", "electron"),
                ("orbits", "electron", "nucleus"),
                ("mediates", "electromagnetic_force", "nucleus"),
            ],
        )

        engine.register_domain(solar)
        engine.register_domain(atom)

        mapping = engine.find_analogy("solar", "atom")
        assert mapping.similarity_score > 0
        assert len(mapping.entity_mappings) > 0

    def test_candidate_inference_generation(self):
        engine = AnalogyEngine()

        source = DomainRepresentation(
            domain_id="source",
            name="Source Domain",
            entities=["A", "B", "C"],
            attributes={"A": {"type": "agent"}, "B": {"type": "patient"}, "C": {"type": "result"}},
            relations=[("causes", "A", "B"), ("produces", "B", "C"), ("enables", "A", "C")],
        )

        target = DomainRepresentation(
            domain_id="target",
            name="Target Domain",
            entities=["X", "Y", "Z"],
            attributes={"X": {"type": "agent"}, "Y": {"type": "patient"}, "Z": {"type": "result"}},
            relations=[("causes", "X", "Y"), ("produces", "Y", "Z")],
            # Missing: ("enables", "X", "Z") - should be inferred
        )

        engine.register_domain(source)
        engine.register_domain(target)

        mapping = engine.find_analogy("source", "target", min_systematicity=0.0)
        # Should generate inference about the missing relation
        assert mapping.similarity_score > 0


class TestCausalGraph:
    """Test causal reasoning engine."""

    def test_dag_construction(self):
        cg = CausalGraph()
        cg.add_variable("X", var_type="treatment")
        cg.add_variable("Y", var_type="outcome")
        cg.add_variable("Z", var_type="confounder")

        cg.add_causal_relation(CausalRelation(cause="Z", effect="X", strength=0.5, confidence=0.8))
        cg.add_causal_relation(CausalRelation(cause="Z", effect="Y", strength=0.6, confidence=0.7))
        cg.add_causal_relation(CausalRelation(cause="X", effect="Y", strength=0.7, confidence=0.9))

        validation = cg.validate_dag()
        assert validation["is_dag"]
        assert validation["nodes"] == 3
        assert validation["edges"] == 3

    def test_backdoor_adjustment(self):
        cg = CausalGraph()
        cg.add_variable("X")
        cg.add_variable("Y")
        cg.add_variable("Z")  # Confounder

        cg.add_causal_relation(CausalRelation(cause="Z", effect="X"))
        cg.add_causal_relation(CausalRelation(cause="Z", effect="Y"))
        cg.add_causal_relation(CausalRelation(cause="X", effect="Y"))

        adjustment = cg.find_backdoor_adjustment("X", "Y")
        assert adjustment is not None
        assert "Z" in adjustment

    def test_confounder_detection(self):
        cg = CausalGraph()
        cg.add_variable("treatment")
        cg.add_variable("outcome")
        cg.add_variable("confounder")

        cg.add_causal_relation(CausalRelation(cause="confounder", effect="treatment"))
        cg.add_causal_relation(CausalRelation(cause="confounder", effect="outcome"))
        cg.add_causal_relation(CausalRelation(cause="treatment", effect="outcome"))

        confounders = cg.find_confounders("treatment", "outcome")
        assert "confounder" in confounders

    def test_causal_path_finding(self):
        cg = CausalGraph()
        for v in ["A", "B", "C", "D"]:
            cg.add_variable(v)

        cg.add_causal_relation(CausalRelation(cause="A", effect="B"))
        cg.add_causal_relation(CausalRelation(cause="B", effect="C"))
        cg.add_causal_relation(CausalRelation(cause="C", effect="D"))

        paths = cg.get_causal_paths("A", "D")
        assert len(paths) >= 1
        assert paths[0] == ["A", "B", "C", "D"]
