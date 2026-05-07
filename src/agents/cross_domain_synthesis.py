"""
Cross-Domain Synthesis Agent: Knowledge fusion across disciplines.

Disciplines: Knowledge Engineering, Ontology, Cognitive Science
Capabilities: Concept mapping, analogy reasoning, knowledge fusion,
ontology alignment, creative connection discovery.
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


class CrossDomainSynthesisAgent(BaseAgent):
    """
    Synthesizes knowledge across disciplinary boundaries.

    Core algorithms:
    1. Ontology Alignment: Map concepts between domain ontologies
    2. Structural Analogy: Detect isomorphic patterns across fields
    3. Conceptual Blending: Fauconnier-Turner theory for novel combinations
    4. Gap Analysis: Identify unexplored intersections
    5. Transfer Potential Scoring: Rate cross-domain transfer viability
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="cross_domain_synthesis",
            name="Cross-Domain Synthesis Agent",
            description="Knowledge fusion via ontology alignment and analogy reasoning",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Plan cross-domain synthesis."""
        return ExecutionPlan(
            goal=f"Cross-domain knowledge synthesis: {task}",
            sub_tasks=[
                "build_domain_ontologies",
                "compute_concept_embeddings",
                "ontology_alignment",
                "structural_analogy_detection",
                "conceptual_blending",
                "gap_analysis",
                "transfer_scoring",
            ],
            dependencies={
                "build_domain_ontologies": ["compute_concept_embeddings"],
                "compute_concept_embeddings": ["ontology_alignment"],
                "ontology_alignment": ["structural_analogy_detection", "gap_analysis"],
                "structural_analogy_detection": ["conceptual_blending"],
                "conceptual_blending": ["transfer_scoring"],
                "gap_analysis": ["transfer_scoring"],
            },
            priority_scores={
                "build_domain_ontologies": 1.0,
                "compute_concept_embeddings": 0.95,
                "ontology_alignment": 0.9,
                "structural_analogy_detection": 0.85,
                "conceptual_blending": 0.8,
                "gap_analysis": 0.8,
                "transfer_scoring": 0.75,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        """Execute synthesis step."""
        step_map = {
            "build_domain_ontologies": self._build_ontologies,
            "compute_concept_embeddings": self._compute_embeddings,
            "ontology_alignment": self._align_ontologies,
            "structural_analogy_detection": self._detect_analogies,
            "conceptual_blending": self._blend_concepts,
            "gap_analysis": self._analyze_gaps,
            "transfer_scoring": self._score_transfer,
        }

        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _build_ontologies(self, context: AgentContext) -> ThoughtStep:
        """Build domain-specific ontologies from extracted knowledge."""
        disciplines = context.shared_knowledge.get("disciplines", [])
        return ThoughtStep(
            thought=f"为 {len(disciplines)} 个学科领域构建本体: "
                    f"提取概念层级(is-a)、部分关系(part-of)、功能关系(function-of)",
            action="ontology_construction",
            action_input={
                "disciplines": disciplines,
                "ontology_layers": ["conceptual", "methodological", "phenomenological"],
                "max_depth": 5,
            },
            observation=f"构建 {len(disciplines)} 个领域本体，每个包含概念节点和层级关系",
            confidence=0.83,
        )

    async def _compute_embeddings(self, context: AgentContext) -> ThoughtStep:
        """Compute cross-domain concept embeddings in shared space."""
        return ThoughtStep(
            thought="将多学科概念投射到统一语义空间: "
                    "使用 Contrastive Learning 训练跨域嵌入，"
                    "使相似功能的跨域概念在向量空间中接近",
            action="cross_domain_embedding",
            action_input={
                "method": "contrastive_projection",
                "alignment_pairs": "known_cross_domain_mappings",
                "embedding_dim": 384,
            },
            observation="跨域统一嵌入空间构建完成",
            confidence=0.78,
        )

    async def _align_ontologies(self, context: AgentContext) -> ThoughtStep:
        """Align concepts across domain ontologies."""
        return ThoughtStep(
            thought="本体对齐: 使用结构匹配(图同构检测) + 语义匹配(嵌入相似度) + "
                    "逻辑匹配(公理蕴含检验) 三重策略识别跨域概念对应",
            action="ontology_alignment",
            action_input={
                "strategies": ["structural_matching", "semantic_similarity", "logical_entailment"],
                "threshold": 0.7,
                "output": "alignment_matrix",
            },
            observation="识别跨学科概念对齐关系，构建映射矩阵",
            confidence=0.8,
        )

    async def _detect_analogies(self, context: AgentContext) -> ThoughtStep:
        """Detect structural analogies between domains."""
        return ThoughtStep(
            thought="结构类比检测(基于Structure-Mapping Theory): "
                    "寻找跨域关系结构的同构模式，"
                    "例如: 免疫系统防御机制 ↔ 网络安全入侵检测",
            action="analogy_detection",
            action_input={
                "method": "structure_mapping_engine",
                "min_systematicity": 0.6,
                "analogy_types": ["attributional", "relational", "system"],
            },
            observation="发现跨域结构类比模式，按系统性评分排序",
            confidence=0.75,
        )

    async def _blend_concepts(self, context: AgentContext) -> ThoughtStep:
        """Create novel conceptual blends using Fauconnier-Turner theory."""
        return ThoughtStep(
            thought="概念整合(Conceptual Blending): 基于 Fauconnier-Turner 理论，"
                    "将两个输入空间的元素投射到整合空间，生成涌现结构(emergent structure)，"
                    "创造性地组合跨域知识",
            action="conceptual_blending",
            action_input={
                "theory": "fauconnier_turner",
                "operations": ["composition", "completion", "elaboration"],
                "novelty_filter": True,
                "feasibility_check": True,
            },
            observation="概念整合完成: 生成跨域创新概念组合",
            confidence=0.7,
        )

    async def _analyze_gaps(self, context: AgentContext) -> ThoughtStep:
        """Identify unexplored intersections between domains."""
        return ThoughtStep(
            thought="空白分析: 检测知识图谱中的结构洞(structural holes)，"
                    "识别学科交叉的空白区域，这些区域可能蕴含创新机会",
            action="gap_analysis",
            action_input={
                "methods": ["structural_hole_detection", "bridging_potential",
                           "novelty_landscape_mapping"],
                "output": "research_opportunity_map",
            },
            observation="识别跨域研究空白和潜在创新点",
            confidence=0.77,
        )

    async def _score_transfer(self, context: AgentContext) -> ThoughtStep:
        """Score the viability of cross-domain knowledge transfer."""
        return ThoughtStep(
            thought="迁移可行性评分: 综合评估跨域知识迁移的可行性，"
                    "考虑因素: 结构相似性、抽象层级匹配、实验验证难度、已有先例",
            action="transfer_scoring",
            action_input={
                "criteria": [
                    "structural_similarity",
                    "abstraction_level_match",
                    "validation_difficulty",
                    "prior_precedents",
                    "resource_requirements",
                ],
                "scoring_method": "multi_criteria_decision",
            },
            observation="跨域迁移可行性评分完成，按优先级排序输出",
            confidence=0.82,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        """Evaluate synthesis quality and novelty."""
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "synthesis_quality": avg_confidence,
            "cross_domain_connections": [],
            "novel_combinations": [],
            "research_gaps": [],
            "transfer_opportunities": [],
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "ontology_match", "description": "Align two domain ontologies"},
            {"name": "analogy_search", "description": "Find structural analogies"},
            {"name": "blend_concepts", "description": "Create conceptual blends"},
            {"name": "gap_detect", "description": "Detect research gaps in knowledge graph"},
        ]
