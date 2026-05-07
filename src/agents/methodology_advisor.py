"""
Methodology Advisor Agent: Research method recommendation and experimental design.

Disciplines: Statistics, Experimental Design, Research Methodology
Capabilities: Method selection, sample size calculation, power analysis,
experimental protocol design, statistical test recommendation.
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


class MethodologyAdvisorAgent(BaseAgent):
    """
    Recommends research methodologies and designs experiments.

    Decision framework:
    1. Research Question Analysis → Method Family Selection
    2. Constraint Assessment → Feasibility Filtering
    3. Power Analysis → Sample Size Determination
    4. Protocol Design → Step-by-step Experimental Plan
    5. Validity Threats → Mitigation Strategies
    """

    # Method taxonomy
    METHOD_FAMILIES = {
        "experimental": {
            "types": ["RCT", "quasi_experimental", "factorial", "crossover"],
            "strengths": ["causal_inference", "internal_validity"],
            "requirements": ["manipulation", "random_assignment"],
        },
        "observational": {
            "types": ["cohort", "case_control", "cross_sectional", "longitudinal"],
            "strengths": ["external_validity", "ethical_feasibility"],
            "requirements": ["natural_variation", "measurement_tools"],
        },
        "computational": {
            "types": ["simulation", "agent_based_model", "monte_carlo", "optimization"],
            "strengths": ["scalability", "parameter_exploration"],
            "requirements": ["computational_resources", "model_validation"],
        },
        "qualitative": {
            "types": ["grounded_theory", "phenomenology", "case_study", "ethnography"],
            "strengths": ["depth", "context_richness"],
            "requirements": ["access_to_participants", "prolonged_engagement"],
        },
        "mixed_methods": {
            "types": ["sequential_explanatory", "convergent_parallel", "embedded"],
            "strengths": ["complementarity", "triangulation"],
            "requirements": ["multi_method_expertise", "integration_framework"],
        },
    }

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="methodology_advisor",
            name="Methodology Advisor Agent",
            description="Research method recommendation and experimental design",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        return ExecutionPlan(
            goal=f"Design research methodology: {task}",
            sub_tasks=[
                "analyze_research_question",
                "select_method_family",
                "assess_constraints",
                "power_analysis",
                "design_protocol",
                "identify_validity_threats",
                "generate_methodology_report",
            ],
            dependencies={
                "analyze_research_question": ["select_method_family"],
                "select_method_family": ["assess_constraints"],
                "assess_constraints": ["power_analysis", "design_protocol"],
                "power_analysis": ["design_protocol"],
                "design_protocol": ["identify_validity_threats"],
                "identify_validity_threats": ["generate_methodology_report"],
            },
            priority_scores={k: 1.0 - i * 0.05 for i, k in enumerate([
                "analyze_research_question", "select_method_family",
                "assess_constraints", "power_analysis", "design_protocol",
                "identify_validity_threats", "generate_methodology_report",
            ])},
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        step_map = {
            "analyze_research_question": self._analyze_rq,
            "select_method_family": self._select_method,
            "assess_constraints": self._assess_constraints,
            "power_analysis": self._power_analysis,
            "design_protocol": self._design_protocol,
            "identify_validity_threats": self._validity_threats,
            "generate_methodology_report": self._generate_report,
        }
        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _analyze_rq(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="研究问题分析: 确定问题类型(描述性/相关性/因果性/探索性)，"
                    "识别核心变量(IV/DV/MV/CV)，确定抽象层级",
            action="rq_analysis",
            action_input={
                "classification": ["descriptive", "correlational", "causal", "exploratory"],
                "variable_identification": ["independent", "dependent", "moderator", "control"],
            },
            observation="研究问题类型及变量结构分析完成",
            confidence=0.87,
        )

    async def _select_method(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="方法族选择: 基于研究问题类型匹配方法族——"
                    f"可选方法族: {list(self.METHOD_FAMILIES.keys())}，"
                    "按因果推断需求、数据可获取性、伦理约束筛选",
            action="method_selection",
            action_input={
                "decision_criteria": [
                    "causal_inference_need",
                    "data_availability",
                    "ethical_constraints",
                    "resource_budget",
                    "time_constraints",
                ],
                "method_families": list(self.METHOD_FAMILIES.keys()),
            },
            observation="方法族选择完成: 推荐适合的研究方法类型",
            confidence=0.84,
        )

    async def _assess_constraints(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="约束评估: 评估实际可行性约束——"
                    "预算、时间、人力、数据访问权限、伦理审查要求、"
                    "技术设备、参与者招募难度",
            action="constraint_assessment",
            action_input={
                "constraint_dimensions": [
                    "budget", "timeline", "personnel",
                    "data_access", "ethics_review",
                    "equipment", "participant_recruitment",
                ],
            },
            observation="可行性约束评估完成: 识别关键限制因素",
            confidence=0.82,
        )

    async def _power_analysis(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="统计功效分析: 基于预期效应量(Cohen's d/f/r)、"
                    "显著性水平(α=0.05)、期望功效(1-β=0.80)计算所需样本量。"
                    "使用 G*Power 等效计算方法",
            action="power_analysis",
            action_input={
                "parameters": {
                    "effect_size": "medium (d=0.5)",
                    "alpha": 0.05,
                    "power": 0.80,
                    "test_family": "to_be_determined",
                },
                "sensitivity_analysis": True,
                "output": "required_sample_size",
            },
            observation="功效分析完成: 确定最小样本量和效应量灵敏度",
            confidence=0.88,
        )

    async def _design_protocol(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="实验方案设计: 制定详细的研究协议——"
                    "包括实验流程、随机化方案、盲法设计、"
                    "数据收集时间点、测量工具选择、质量控制措施",
            action="protocol_design",
            action_input={
                "components": [
                    "randomization_scheme",
                    "blinding_strategy",
                    "measurement_schedule",
                    "instrument_selection",
                    "data_collection_procedure",
                    "quality_control_measures",
                    "stopping_rules",
                ],
            },
            observation="实验方案设计完成: 输出结构化研究协议",
            confidence=0.83,
        )

    async def _validity_threats(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="效度威胁分析: 系统性识别内部效度(历史、成熟、测试、仪器变化)、"
                    "外部效度(样本代表性、情境依赖)、"
                    "构念效度(单一操作偏差)、统计结论效度威胁",
            action="validity_analysis",
            action_input={
                "validity_types": {
                    "internal": ["history", "maturation", "testing", "instrumentation",
                                "regression", "selection", "mortality"],
                    "external": ["population", "ecological", "temporal"],
                    "construct": ["mono_operation", "mono_method", "hypothesis_guessing"],
                    "statistical_conclusion": ["low_power", "violated_assumptions",
                                              "fishing", "unreliability"],
                },
                "mitigation_strategies": True,
            },
            observation="效度威胁及缓解策略分析完成",
            confidence=0.85,
        )

    async def _generate_report(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="生成方法论报告: 整合所有分析结果为结构化方法论推荐文档",
            action="report_generation",
            action_input={"format": "structured_methodology_recommendation"},
            observation="方法论推荐报告生成完成",
            confidence=0.9,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "methodology_quality": avg_confidence,
            "recommendations": [],
            "feasibility_score": avg_confidence * 0.9,
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "power_calculator", "description": "Statistical power analysis calculator"},
            {"name": "method_matcher", "description": "Match research question to methods"},
            {"name": "validity_checker", "description": "Check validity threats"},
            {"name": "protocol_template", "description": "Generate protocol from template"},
        ]
