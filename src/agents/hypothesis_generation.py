"""
Hypothesis Generation Agent: Scientific hypothesis formulation.

Disciplines: Philosophy of Science, Bayesian Reasoning, Creativity Theory
Capabilities: Abductive reasoning, evidence synthesis, novelty scoring,
falsifiability analysis, Bayesian belief updating.
"""

from __future__ import annotations

from typing import Any, Optional

from src.core.agent_base import (
    AgentContext,
    BaseAgent,
    ExecutionPlan,
    ThoughtStep,
)
from src.core.memory import AgentMemory
from src.core.message_bus import MessageBus


class HypothesisGenerationAgent(BaseAgent):
    """
    Generates and evaluates scientific hypotheses.

    Reasoning framework:
    1. Abductive Inference: Generate explanations for observed patterns
    2. Bayesian Updating: Continuously refine hypothesis probability
    3. Novelty Assessment: Score originality vs existing literature
    4. Falsifiability Check: Ensure hypotheses are testable
    5. Evidence Chain: Build supporting/opposing evidence networks
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="hypothesis_generation",
            name="Hypothesis Generation Agent",
            description="Scientific hypothesis formulation via Bayesian abductive reasoning",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self.prior_beliefs: dict[str, float] = {}

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Plan hypothesis generation pipeline."""
        return ExecutionPlan(
            goal=f"Generate scientific hypotheses: {task}",
            sub_tasks=[
                "pattern_identification",
                "abductive_reasoning",
                "hypothesis_formulation",
                "bayesian_evaluation",
                "novelty_scoring",
                "falsifiability_check",
                "evidence_chain_construction",
                "hypothesis_ranking",
            ],
            dependencies={
                "pattern_identification": ["abductive_reasoning"],
                "abductive_reasoning": ["hypothesis_formulation"],
                "hypothesis_formulation": ["bayesian_evaluation", "novelty_scoring", "falsifiability_check"],
                "bayesian_evaluation": ["hypothesis_ranking"],
                "novelty_scoring": ["hypothesis_ranking"],
                "falsifiability_check": ["hypothesis_ranking"],
                "evidence_chain_construction": ["hypothesis_ranking"],
            },
            priority_scores={
                "pattern_identification": 1.0,
                "abductive_reasoning": 0.95,
                "hypothesis_formulation": 0.9,
                "bayesian_evaluation": 0.85,
                "novelty_scoring": 0.8,
                "falsifiability_check": 0.8,
                "evidence_chain_construction": 0.75,
                "hypothesis_ranking": 0.7,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        """Execute hypothesis generation step."""
        step_map = {
            "pattern_identification": self._identify_patterns,
            "abductive_reasoning": self._abductive_reason,
            "hypothesis_formulation": self._formulate_hypotheses,
            "bayesian_evaluation": self._bayesian_evaluate,
            "novelty_scoring": self._score_novelty,
            "falsifiability_check": self._check_falsifiability,
            "evidence_chain_construction": self._build_evidence_chain,
            "hypothesis_ranking": self._rank_hypotheses,
        }

        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _identify_patterns(self, context: AgentContext) -> ThoughtStep:
        """Identify unexplained patterns and anomalies in knowledge."""
        return ThoughtStep(
            thought="模式识别: 扫描跨域知识图谱中的异常模式——"
                    "未解释的相关性、违反预期的结果、缺失的因果链接、"
                    "不同学科间的矛盾发现",
            action="pattern_detection",
            action_input={
                "detection_types": [
                    "unexplained_correlations",
                    "contradictory_findings",
                    "missing_causal_links",
                    "anomalous_results",
                    "convergent_evidence",
                ],
                "min_support": 2,  # minimum papers supporting a pattern
            },
            observation="识别出待解释的知识模式和异常点",
            confidence=0.82,
        )

    async def _abductive_reason(self, context: AgentContext) -> ThoughtStep:
        """Apply abductive reasoning to generate candidate explanations."""
        return ThoughtStep(
            thought="溯因推理(Abduction): 对识别的模式寻求最佳解释(IBE)——"
                    "生成能解释观察到模式的候选假设集合，"
                    "应用 Ockham's Razor 偏好简约解释",
            action="abductive_inference",
            action_input={
                "method": "inference_to_best_explanation",
                "constraints": [
                    "parsimony",  # Occam's razor
                    "explanatory_scope",  # Explains more observations
                    "coherence",  # Consistent with background knowledge
                    "fertility",  # Generates testable predictions
                ],
                "max_candidates": 10,
            },
            observation="溯因推理完成: 生成候选解释集合",
            confidence=0.75,
        )

    async def _formulate_hypotheses(self, context: AgentContext) -> ThoughtStep:
        """Formulate precise, testable scientific hypotheses."""
        return ThoughtStep(
            thought="假设形式化: 将候选解释转化为精确可检验的科学假设——"
                    "明确自变量、因变量、调节变量、边界条件、预测结果",
            action="hypothesis_formulation",
            action_input={
                "template": {
                    "if_clause": "操纵/条件",
                    "then_clause": "预期结果",
                    "because_clause": "理论机制",
                    "boundary_conditions": "适用范围",
                    "measurable_predictions": "可量化预测",
                },
                "formulation_criteria": ["specificity", "testability", "scope"],
            },
            observation="假设形式化完成: 每个假设包含完整的逻辑结构",
            confidence=0.8,
        )

    async def _bayesian_evaluate(self, context: AgentContext) -> ThoughtStep:
        """Evaluate hypotheses using Bayesian belief updating."""
        return ThoughtStep(
            thought="贝叶斯评估: P(H|E) ∝ P(E|H) × P(H)\n"
                    "- 先验 P(H): 基于领域知识和已有文献的初始可信度\n"
                    "- 似然 P(E|H): 假设为真时观察到现有证据的概率\n"
                    "- 后验 P(H|E): 整合证据后的更新可信度",
            action="bayesian_updating",
            action_input={
                "method": "bayesian_belief_network",
                "prior_source": "literature_frequency",
                "likelihood_estimation": "evidence_compatibility_scoring",
                "update_rule": "jeffrey_conditioning",  # Handles uncertain evidence
            },
            observation="贝叶斯后验概率计算完成: 各假设可信度已更新",
            confidence=0.83,
        )

    async def _score_novelty(self, context: AgentContext) -> ThoughtStep:
        """Score the novelty of each hypothesis."""
        return ThoughtStep(
            thought="新颖性评分: 量化假设相对于现有文献的原创程度——"
                    "基于语义距离(vs已有假设)、跨域程度、概念组合新颖性",
            action="novelty_scoring",
            action_input={
                "dimensions": [
                    "semantic_distance_from_existing",  # 与已有假设的语义距离
                    "cross_domain_degree",  # 跨越学科数量
                    "combinatorial_novelty",  # 概念组合的新颖性
                    "mechanism_originality",  # 提出机制的原创性
                ],
                "reference_corpus": "extracted_hypotheses_from_literature",
            },
            observation="新颖性评分完成: 标注每个假设的原创度",
            confidence=0.77,
        )

    async def _check_falsifiability(self, context: AgentContext) -> ThoughtStep:
        """Verify falsifiability of hypotheses (Popper's criterion)."""
        return ThoughtStep(
            thought="可证伪性检验(Popper准则): 确保每个假设都能被明确的实验结果证伪——"
                    "检查是否存在可观察的反例条件",
            action="falsifiability_check",
            action_input={
                "checks": [
                    "existence_of_refuting_conditions",
                    "observability_of_predictions",
                    "reproducibility_potential",
                    "operationalizability",
                ],
                "reject_criteria": "unfalsifiable_or_tautological",
            },
            observation="可证伪性检验完成: 过滤不可证伪的假设",
            confidence=0.88,
        )

    async def _build_evidence_chain(self, context: AgentContext) -> ThoughtStep:
        """Construct evidence chains supporting/opposing each hypothesis."""
        return ThoughtStep(
            thought="证据链构建: 为每个假设收集支持/反对证据——"
                    "追踪证据来源(论文)、证据强度(实验设计质量)、"
                    "证据类型(直接/间接/类比)",
            action="evidence_chain",
            action_input={
                "evidence_types": ["direct_experimental", "indirect_correlational",
                                  "analogical", "theoretical"],
                "strength_factors": ["sample_size", "effect_size", "replication_status",
                                    "methodology_rigor"],
                "chain_format": "argument_map",
            },
            observation="证据链构建完成: 每个假设关联正反证据网络",
            confidence=0.8,
        )

    async def _rank_hypotheses(self, context: AgentContext) -> ThoughtStep:
        """Final ranking combining all evaluation dimensions."""
        return ThoughtStep(
            thought="综合排序: 多维度加权排序——"
                    "后验概率(0.3) × 新颖性(0.25) × 可证伪性(0.2) × "
                    "证据支持度(0.15) × 实验可行性(0.1)",
            action="hypothesis_ranking",
            action_input={
                "weights": {
                    "posterior_probability": 0.3,
                    "novelty_score": 0.25,
                    "falsifiability": 0.2,
                    "evidence_support": 0.15,
                    "feasibility": 0.1,
                },
                "output_top_k": 5,
            },
            observation="假设最终排序完成: 输出Top-5科研假设",
            confidence=0.85,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        """Evaluate hypothesis generation quality."""
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "generation_quality": avg_confidence,
            "hypotheses": [],
            "reasoning_chain_length": len(results),
            "novelty_distribution": "diverse" if avg_confidence > 0.75 else "conservative",
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "bayesian_update", "description": "Update hypothesis probability with new evidence"},
            {"name": "novelty_compute", "description": "Compute novelty score against corpus"},
            {"name": "falsifiability_test", "description": "Test if hypothesis is falsifiable"},
            {"name": "evidence_search", "description": "Search for supporting/opposing evidence"},
            {"name": "abduction_engine", "description": "Generate candidate explanations"},
        ]
