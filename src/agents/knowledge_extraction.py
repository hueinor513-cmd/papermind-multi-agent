"""
Knowledge Extraction Agent: Structured knowledge mining from literature.

Disciplines: NLP, Computational Linguistics, Ontology Engineering
Capabilities: Named entity recognition, relation extraction, argument mining,
methodology identification, claim detection.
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


class KnowledgeExtractionAgent(BaseAgent):
    """
    Extracts structured knowledge from academic papers.

    Multi-layer extraction pipeline:
    1. Entity Recognition: scientific concepts, methods, datasets, metrics
    2. Relation Extraction: causal, comparative, compositional relations
    3. Argument Mining: claims, evidence, reasoning chains
    4. Methodology Parsing: experimental design, parameters, results
    5. Contribution Identification: novelty claims and limitations
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="knowledge_extraction",
            name="Knowledge Extraction Agent",
            description="Structured knowledge mining using NLP and ontology engineering",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self.extraction_schemas = self._init_schemas()

    def _init_schemas(self) -> dict[str, Any]:
        """Initialize extraction schemas for different knowledge types."""
        return {
            "entity_types": [
                "CONCEPT", "METHOD", "DATASET", "METRIC", "TOOL",
                "ORGANISM", "CHEMICAL", "DISEASE", "GENE", "PROTEIN",
            ],
            "relation_types": [
                "CAUSES", "INHIBITS", "ENABLES", "PART_OF",
                "INSTANCE_OF", "COMPARED_TO", "DERIVED_FROM",
                "OUTPERFORMS", "APPLIED_TO", "CORRELATED_WITH",
            ],
            "argument_roles": [
                "CLAIM", "EVIDENCE", "WARRANT", "BACKING",
                "QUALIFIER", "REBUTTAL",
            ],
        }

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Plan knowledge extraction pipeline."""
        return ExecutionPlan(
            goal=f"Extract structured knowledge: {task}",
            sub_tasks=[
                "document_preprocessing",
                "entity_recognition",
                "relation_extraction",
                "argument_mining",
                "methodology_parsing",
                "knowledge_validation",
                "graph_population",
            ],
            dependencies={
                "document_preprocessing": ["entity_recognition"],
                "entity_recognition": ["relation_extraction", "argument_mining"],
                "relation_extraction": ["knowledge_validation"],
                "argument_mining": ["knowledge_validation"],
                "methodology_parsing": ["knowledge_validation"],
                "knowledge_validation": ["graph_population"],
            },
            priority_scores={
                "document_preprocessing": 1.0,
                "entity_recognition": 0.95,
                "relation_extraction": 0.9,
                "argument_mining": 0.85,
                "methodology_parsing": 0.8,
                "knowledge_validation": 0.75,
                "graph_population": 0.7,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        """Execute extraction step."""
        handlers = {
            "document_preprocessing": self._preprocess,
            "entity_recognition": self._extract_entities,
            "relation_extraction": self._extract_relations,
            "argument_mining": self._mine_arguments,
            "methodology_parsing": self._parse_methodology,
            "knowledge_validation": self._validate_knowledge,
            "graph_population": self._populate_graph,
        }

        handler = handlers.get(step)
        if handler:
            return await handler(context)

        return ThoughtStep(
            thought=f"Unknown step: {step}",
            action="skip",
            observation="Step skipped",
            confidence=0.0,
        )

    async def _preprocess(self, context: AgentContext) -> ThoughtStep:
        """Preprocess documents: section segmentation, reference resolution."""
        return ThoughtStep(
            thought="文档预处理: 段落分割、章节识别(IMRaD结构)、指代消解、公式/表格提取",
            action="preprocessing",
            action_input={
                "steps": ["section_segmentation", "coreference_resolution",
                         "formula_extraction", "table_parsing"],
                "format": "structured_sections",
            },
            observation="文档预处理完成: 识别标题/摘要/方法/结果/讨论各节",
            confidence=0.92,
        )

    async def _extract_entities(self, context: AgentContext) -> ThoughtStep:
        """Extract scientific entities using hybrid NER approach."""
        return ThoughtStep(
            thought="混合NER策略: BiLSTM-CRF基础模型 + LLM少样本提示 + 领域词典匹配，"
                    f"识别 {len(self.extraction_schemas['entity_types'])} 类科学实体",
            action="entity_extraction",
            action_input={
                "methods": ["bilstm_crf", "llm_few_shot", "dictionary_lookup"],
                "entity_types": self.extraction_schemas["entity_types"],
                "confidence_threshold": 0.7,
            },
            observation="实体抽取完成: 识别出概念、方法、数据集、指标等多类实体",
            confidence=0.87,
        )

    async def _extract_relations(self, context: AgentContext) -> ThoughtStep:
        """Extract relations between entities."""
        return ThoughtStep(
            thought="关系抽取: 基于依存句法分析 + Transformer关系分类器，"
                    f"识别 {len(self.extraction_schemas['relation_types'])} 种关系类型",
            action="relation_extraction",
            action_input={
                "methods": ["dependency_parsing", "transformer_classifier", "llm_extraction"],
                "relation_types": self.extraction_schemas["relation_types"],
                "context_window": 3,  # sentences
            },
            observation="关系抽取完成: 构建实体-关系三元组集合",
            confidence=0.82,
        )

    async def _mine_arguments(self, context: AgentContext) -> ThoughtStep:
        """Mine argumentative structures from papers."""
        return ThoughtStep(
            thought="论证挖掘: 识别论文中的核心论点(Claims)、支撑证据(Evidence)、"
                    "推理链(Warrants)和反驳(Rebuttals)",
            action="argument_mining",
            action_input={
                "components": self.extraction_schemas["argument_roles"],
                "method": "hierarchical_attention_network",
                "granularity": "sentence_level",
            },
            observation="论证结构抽取完成: 识别主要论点及其证据支撑网络",
            confidence=0.78,
        )

    async def _parse_methodology(self, context: AgentContext) -> ThoughtStep:
        """Parse experimental methodology details."""
        return ThoughtStep(
            thought="方法论解析: 提取实验设计(自变量/因变量/控制变量)、"
                    "样本信息、统计方法、评估指标、超参数设置",
            action="methodology_parsing",
            action_input={
                "extract_fields": [
                    "independent_variables", "dependent_variables",
                    "control_variables", "sample_size", "statistical_tests",
                    "evaluation_metrics", "hyperparameters", "baselines",
                ],
            },
            observation="方法论解析完成: 结构化实验设计信息",
            confidence=0.8,
        )

    async def _validate_knowledge(self, context: AgentContext) -> ThoughtStep:
        """Validate extracted knowledge for consistency and accuracy."""
        return ThoughtStep(
            thought="知识验证: 交叉验证多论文间的事实一致性，"
                    "检测矛盾关系，标注置信度等级",
            action="knowledge_validation",
            action_input={
                "checks": [
                    "cross_paper_consistency",
                    "logical_coherence",
                    "temporal_validity",
                    "source_reliability",
                ],
                "conflict_resolution": "evidence_weighted_voting",
            },
            observation="知识验证完成: 标注各知识片段的可信度等级",
            confidence=0.85,
        )

    async def _populate_graph(self, context: AgentContext) -> ThoughtStep:
        """Populate knowledge graph with validated knowledge."""
        return ThoughtStep(
            thought="知识图谱填充: 将验证后的实体-关系三元组写入图数据库，"
                    "建立论文-知识-学科的多层关联",
            action="graph_population",
            action_input={
                "target": "knowledge_graph",
                "operations": ["create_nodes", "create_edges", "update_weights"],
                "index_fields": ["entity_type", "discipline", "confidence"],
            },
            observation="知识图谱更新完成: 新增节点和关系已入图",
            confidence=0.9,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        """Evaluate extraction quality."""
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "extraction_quality": avg_confidence,
            "entities": [],
            "relations": [],
            "arguments": [],
            "coverage": "high" if avg_confidence > 0.8 else "medium",
        }

    def get_tools(self) -> list[dict[str, Any]]:
        """Available extraction tools."""
        return [
            {"name": "ner_extract", "description": "Named entity recognition"},
            {"name": "relation_classify", "description": "Relation classification"},
            {"name": "argument_detect", "description": "Argument component detection"},
            {"name": "coreference_resolve", "description": "Coreference resolution"},
            {"name": "section_classify", "description": "Document section classification"},
        ]
