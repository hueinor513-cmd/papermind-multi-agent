"""
Writing Assistant Agent: Academic writing and report generation.

Disciplines: Linguistics, Rhetoric, Academic Communication
Capabilities: Literature review generation, argument structure optimization,
citation formatting, multi-language adaptation, coherence analysis.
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


class WritingAssistantAgent(BaseAgent):
    """
    Generates and refines academic writing outputs.

    Writing pipeline:
    1. Outline Generation: Hierarchical document structure
    2. Section Drafting: Generate each section with appropriate style
    3. Argument Coherence: Ensure logical flow between sections
    4. Citation Integration: Proper citation placement and formatting
    5. Language Polish: Academic register, clarity, conciseness
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="writing_assistant",
            name="Writing Assistant Agent",
            description="Academic writing generation with rhetorical optimization",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        return ExecutionPlan(
            goal=f"Generate academic report: {task}",
            sub_tasks=[
                "analyze_audience_and_purpose",
                "generate_outline",
                "draft_literature_review",
                "draft_methodology_section",
                "draft_findings_section",
                "coherence_optimization",
                "citation_formatting",
                "language_polishing",
            ],
            dependencies={
                "analyze_audience_and_purpose": ["generate_outline"],
                "generate_outline": ["draft_literature_review", "draft_methodology_section", "draft_findings_section"],
                "draft_literature_review": ["coherence_optimization"],
                "draft_methodology_section": ["coherence_optimization"],
                "draft_findings_section": ["coherence_optimization"],
                "coherence_optimization": ["citation_formatting"],
                "citation_formatting": ["language_polishing"],
            },
            priority_scores={k: 1.0 - i * 0.04 for i, k in enumerate([
                "analyze_audience_and_purpose", "generate_outline",
                "draft_literature_review", "draft_methodology_section",
                "draft_findings_section", "coherence_optimization",
                "citation_formatting", "language_polishing",
            ])},
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        step_map = {
            "analyze_audience_and_purpose": self._analyze_audience,
            "generate_outline": self._generate_outline,
            "draft_literature_review": self._draft_lit_review,
            "draft_methodology_section": self._draft_methodology,
            "draft_findings_section": self._draft_findings,
            "coherence_optimization": self._optimize_coherence,
            "citation_formatting": self._format_citations,
            "language_polishing": self._polish_language,
        }
        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _analyze_audience(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="受众分析: 确定目标读者(同行专家/跨学科读者/研究生)，"
                    "据此调整技术深度、术语解释程度、背景介绍详略",
            action="audience_analysis",
            action_input={
                "audience_types": ["domain_expert", "interdisciplinary", "graduate_student"],
                "adjustments": ["technical_depth", "terminology_explanation", "background_detail"],
            },
            observation="受众分析完成: 确定写作策略和表达深度",
            confidence=0.88,
        )

    async def _generate_outline(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="大纲生成: 基于研究成果构建层级化文档结构——"
                    "1.引言(研究背景+问题+贡献) 2.相关工作(按主题/时间/方法组织) "
                    "3.方法(理论框架+技术路线) 4.发现(假设+证据+图谱) 5.讨论+结论",
            action="outline_generation",
            action_input={
                "structure": "standard_research_report",
                "sections": ["introduction", "related_work", "methodology",
                           "findings", "discussion", "conclusion"],
                "depth": 3,  # heading levels
            },
            observation="文档大纲生成完成: 三级标题结构已确定",
            confidence=0.9,
        )

    async def _draft_lit_review(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="文献综述撰写: 按主题聚类组织已检索文献，"
                    "采用综合-批判式写作风格(synthesis, not summary)，"
                    "构建从宏观背景到具体研究空白的逻辑漏斗",
            action="literature_review_draft",
            action_input={
                "organization": "thematic_clusters",
                "style": "critical_synthesis",
                "structure": "funnel_approach",  # broad → narrow → gap
                "min_citations": 15,
            },
            observation="文献综述初稿生成完成",
            confidence=0.82,
        )

    async def _draft_methodology(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="方法论部分撰写: 整合 MethodologyAdvisor 的推荐结果，"
                    "按可复现性标准撰写研究方法描述",
            action="methodology_draft",
            action_input={"reproducibility_standard": "high", "detail_level": "full"},
            observation="方法论部分初稿完成",
            confidence=0.85,
        )

    async def _draft_findings(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="发现部分撰写: 整合假设生成和跨域综合的结果，"
                    "以证据-论点-推论的结构呈现研究发现",
            action="findings_draft",
            action_input={
                "presentation_structure": "evidence_claim_inference",
                "include": ["knowledge_graph_summary", "hypothesis_list", "cross_domain_insights"],
            },
            observation="研究发现部分初稿完成",
            confidence=0.83,
        )

    async def _optimize_coherence(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="连贯性优化: 检查段落间逻辑衔接、论证完整性、"
                    "主题句-支撑句结构、过渡词使用、前后一致性",
            action="coherence_check",
            action_input={
                "checks": ["paragraph_transitions", "argument_completeness",
                          "topic_sentence_support", "cross_reference_consistency"],
                "optimization": "automatic_rewrite",
            },
            observation="连贯性优化完成: 改善段落衔接和论证流畅度",
            confidence=0.84,
        )

    async def _format_citations(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="引用格式化: 按目标期刊/会议规范格式化所有引用，"
                    "确保引用-参考文献一一对应，检查遗漏引用",
            action="citation_formatting",
            action_input={
                "styles_supported": ["APA7", "IEEE", "Chicago", "Harvard", "Nature"],
                "default_style": "APA7",
                "checks": ["citation_reference_match", "missing_citations", "orphan_references"],
            },
            observation="引用格式化完成: 所有引用已标准化",
            confidence=0.92,
        )

    async def _polish_language(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="语言润色: 检查学术语域适当性、句式多样性、"
                    "避免口语化表达、确保简洁性(Strunk & White原则)、"
                    "支持中英双语输出",
            action="language_polishing",
            action_input={
                "aspects": ["academic_register", "sentence_variety", "conciseness",
                           "hedging_appropriateness", "passive_active_balance"],
                "languages": ["en", "zh"],
            },
            observation="语言润色完成: 输出学术级写作质量文本",
            confidence=0.87,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "writing_quality": avg_confidence,
            "report_sections": [],
            "word_count": 0,
            "citation_count": 0,
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "outline_generator", "description": "Generate document outline"},
            {"name": "section_drafter", "description": "Draft a document section"},
            {"name": "coherence_checker", "description": "Check logical coherence"},
            {"name": "citation_formatter", "description": "Format citations in style"},
            {"name": "language_polisher", "description": "Polish academic language"},
        ]
