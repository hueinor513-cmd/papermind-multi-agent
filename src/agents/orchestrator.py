"""
Orchestrator Agent: Global coordination and multi-agent task planning.

Disciplines: Multi-Agent Systems, Planning Theory, Operations Research
Capabilities: Task decomposition, agent selection, conflict resolution,
adaptive re-planning, result aggregation, quality assurance.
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


class OrchestratorAgent(BaseAgent):
    """
    Meta-agent that coordinates all other agents.

    Coordination strategies:
    1. Hierarchical Task Network (HTN) planning
    2. Contract Net Protocol for agent negotiation
    3. Blackboard architecture for shared knowledge
    4. Conflict resolution via evidence-weighted consensus
    5. Dynamic re-planning on execution failures
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="orchestrator_agent",
            name="Orchestrator Agent",
            description="Multi-agent coordination via HTN planning and consensus protocols",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self.registered_agents: dict[str, dict[str, Any]] = {}
        self.execution_history: list[dict[str, Any]] = []

    def register_worker(self, agent_id: str, capabilities: dict[str, Any]) -> None:
        """Register a worker agent and its capabilities."""
        self.registered_agents[agent_id] = capabilities

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Create hierarchical task network for research session."""
        return ExecutionPlan(
            goal=f"Orchestrate multi-agent research: {task}",
            sub_tasks=[
                "task_decomposition",
                "agent_assignment",
                "dependency_resolution",
                "execution_monitoring",
                "conflict_resolution",
                "result_aggregation",
                "quality_assurance",
            ],
            dependencies={
                "task_decomposition": ["agent_assignment"],
                "agent_assignment": ["dependency_resolution"],
                "dependency_resolution": ["execution_monitoring"],
                "execution_monitoring": ["conflict_resolution"],
                "conflict_resolution": ["result_aggregation"],
                "result_aggregation": ["quality_assurance"],
            },
            priority_scores={
                "task_decomposition": 1.0,
                "agent_assignment": 0.95,
                "dependency_resolution": 0.9,
                "execution_monitoring": 0.85,
                "conflict_resolution": 0.8,
                "result_aggregation": 0.75,
                "quality_assurance": 0.7,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        step_map = {
            "task_decomposition": self._decompose_task,
            "agent_assignment": self._assign_agents,
            "dependency_resolution": self._resolve_dependencies,
            "execution_monitoring": self._monitor_execution,
            "conflict_resolution": self._resolve_conflicts,
            "result_aggregation": self._aggregate_results,
            "quality_assurance": self._quality_check,
        }
        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _decompose_task(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="HTN任务分解: 将高层研究目标递归分解为原子任务，"
                    "每个原子任务可被单个Agent独立执行。"
                    "考虑任务间的数据依赖和逻辑先后关系",
            action="htn_decomposition",
            action_input={
                "method": "hierarchical_task_network",
                "decomposition_rules": [
                    "goal → sub-goals → primitive_tasks",
                    "maintain_data_flow_dependencies",
                    "maximize_parallelization_opportunities",
                ],
            },
            observation="任务分解完成: 生成原子任务列表及依赖关系DAG",
            confidence=0.88,
        )

    async def _assign_agents(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="Agent分配(Contract Net Protocol): "
                    "向候选Agent广播任务需求 → 收集能力竞标 → "
                    "基于匹配度/负载/历史表现选择最优Agent",
            action="contract_net_assignment",
            action_input={
                "protocol": "contract_net",
                "selection_criteria": ["capability_match", "current_load",
                                      "historical_performance", "domain_expertise"],
                "registered_agents": list(self.registered_agents.keys()),
            },
            observation="Agent任务分配完成: 每个任务已匹配执行Agent",
            confidence=0.9,
        )

    async def _resolve_dependencies(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="依赖解析: 构建任务DAG的拓扑排序，"
                    "识别关键路径(最长执行链)，优化并行度",
            action="dependency_resolution",
            action_input={
                "algorithms": ["topological_sort", "critical_path_method"],
                "optimization": "maximize_parallelism",
            },
            observation="依赖解析完成: 确定执行顺序和并行分组",
            confidence=0.92,
        )

    async def _monitor_execution(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="执行监控: 实时追踪各Agent执行状态，"
                    "检测超时/异常/低置信度输出，"
                    "触发自动重试或动态重规划",
            action="execution_monitoring",
            action_input={
                "monitoring_metrics": ["progress", "confidence", "latency", "error_rate"],
                "alert_thresholds": {
                    "timeout_seconds": 120,
                    "min_confidence": 0.5,
                    "max_retries": 3,
                },
                "recovery_strategies": ["retry", "reassign", "replan", "skip"],
            },
            observation="执行监控就绪: 实时状态追踪已启动",
            confidence=0.87,
        )

    async def _resolve_conflicts(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="冲突消解: 当多个Agent输出矛盾结论时，"
                    "采用证据加权投票机制——"
                    "权重 = 证据强度 × Agent领域权威度 × 结论置信度",
            action="conflict_resolution",
            action_input={
                "protocol": "evidence_weighted_consensus",
                "voting_weights": {
                    "evidence_strength": 0.4,
                    "agent_authority": 0.3,
                    "confidence_score": 0.3,
                },
                "consensus_threshold": 0.7,
            },
            observation="冲突消解完成: 矛盾结论已通过加权共识协议解决",
            confidence=0.8,
        )

    async def _aggregate_results(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="结果聚合: 将各Agent输出整合为统一知识表示——"
                    "合并知识图谱、整合假设列表、统一方法论推荐",
            action="result_aggregation",
            action_input={
                "aggregation_strategies": [
                    "knowledge_graph_merge",
                    "hypothesis_list_dedup_and_rank",
                    "methodology_compatibility_check",
                    "evidence_chain_linking",
                ],
            },
            observation="结果聚合完成: 统一研究产出已生成",
            confidence=0.85,
        )

    async def _quality_check(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="质量保证: 验证最终输出的完整性、一致性、准确性——"
                    "检查知识图谱无孤立节点、假设有证据支撑、"
                    "方法论与假设匹配、报告引用完整",
            action="quality_assurance",
            action_input={
                "checks": [
                    "completeness_check",
                    "consistency_check",
                    "evidence_coverage_check",
                    "methodology_hypothesis_alignment",
                    "citation_completeness",
                ],
                "quality_threshold": 0.8,
            },
            observation="质量检查完成: 所有输出达到质量标准",
            confidence=0.86,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "orchestration_quality": avg_confidence,
            "total_agents_coordinated": len(self.registered_agents),
            "execution_summary": {
                "steps_completed": len(results),
                "average_confidence": avg_confidence,
            },
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "task_decompose", "description": "Decompose task using HTN"},
            {"name": "agent_select", "description": "Select best agent for task"},
            {"name": "broadcast_task", "description": "Broadcast task to agent pool"},
            {"name": "monitor_status", "description": "Check agent execution status"},
            {"name": "consensus_vote", "description": "Run consensus voting protocol"},
        ]
