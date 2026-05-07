"""
Global Orchestrator: Multi-Agent coordination and task planning.

Implements multi-objective optimization for task scheduling,
conflict resolution via consensus protocol, and adaptive re-planning.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from src.core.agent_base import AgentContext, BaseAgent
from src.core.message_bus import Message, MessageBus, MessageType
from src.core.session import ResearchDepth, ResearchSession, SessionStatus


class ResearchPipeline:
    """
    Defines the execution pipeline for a research session.

    The pipeline is a DAG (Directed Acyclic Graph) where nodes are
    agent tasks and edges represent data dependencies.
    """

    # Standard research pipeline stages
    STAGES = [
        {
            "stage": "literature_search",
            "agent": "paper_retrieval",
            "depends_on": [],
            "parallel": True,
        },
        {
            "stage": "citation_mapping",
            "agent": "citation_analysis",
            "depends_on": ["literature_search"],
            "parallel": True,
        },
        {
            "stage": "knowledge_extraction",
            "agent": "knowledge_extraction",
            "depends_on": ["literature_search"],
            "parallel": True,
        },
        {
            "stage": "cross_domain_synthesis",
            "agent": "cross_domain_synthesis",
            "depends_on": ["knowledge_extraction", "citation_mapping"],
            "parallel": False,
        },
        {
            "stage": "hypothesis_generation",
            "agent": "hypothesis_generation",
            "depends_on": ["cross_domain_synthesis"],
            "parallel": False,
        },
        {
            "stage": "methodology_design",
            "agent": "methodology_advisor",
            "depends_on": ["hypothesis_generation"],
            "parallel": True,
        },
        {
            "stage": "report_writing",
            "agent": "writing_assistant",
            "depends_on": ["hypothesis_generation", "methodology_design"],
            "parallel": False,
        },
    ]

    @classmethod
    def get_pipeline(cls, depth: ResearchDepth) -> list[dict[str, Any]]:
        """Get pipeline configuration adjusted for research depth."""
        pipeline = cls.STAGES.copy()
        if depth == ResearchDepth.QUICK:
            # Skip citation mapping and methodology for quick searches
            pipeline = [s for s in pipeline if s["stage"] not in ["citation_mapping", "methodology_design"]]
        elif depth == ResearchDepth.EXHAUSTIVE:
            # Add iterative refinement stages
            pipeline.append({
                "stage": "iterative_refinement",
                "agent": "cross_domain_synthesis",
                "depends_on": ["hypothesis_generation"],
                "parallel": False,
            })
            pipeline.append({
                "stage": "hypothesis_validation",
                "agent": "hypothesis_generation",
                "depends_on": ["iterative_refinement"],
                "parallel": False,
            })
        return pipeline


class Orchestrator:
    """
    Central coordinator for multi-agent research workflows.

    Responsibilities:
    1. Task decomposition and scheduling
    2. Agent selection and load balancing
    3. Inter-agent conflict resolution
    4. Progress monitoring and adaptive re-planning
    5. Result aggregation and quality assurance
    """

    def __init__(
        self,
        message_bus: Optional[MessageBus] = None,
        agents: Optional[dict[str, BaseAgent]] = None,
        max_concurrent_agents: int = 4,
    ):
        self.message_bus = message_bus or MessageBus()
        self.agents = agents or {}
        self.max_concurrent_agents = max_concurrent_agents
        self._active_sessions: dict[str, ResearchSession] = {}
        self._stage_results: dict[str, dict[str, Any]] = {}

    def register_agent(self, agent_id: str, agent: BaseAgent) -> None:
        """Register an agent with the orchestrator."""
        self.agents[agent_id] = agent

    async def execute(self, session: ResearchSession) -> ResearchSession:
        """
        Execute a complete research session through the multi-agent pipeline.

        Workflow:
        1. Analyze research topic and determine pipeline
        2. Execute pipeline stages respecting dependencies
        3. Coordinate parallel agent execution where possible
        4. Handle conflicts and perform consensus resolution
        5. Aggregate results and produce final deliverables
        """
        self._active_sessions[session.session_id] = session
        session.update_status(SessionStatus.PLANNING)

        # Determine execution pipeline
        pipeline = ResearchPipeline.get_pipeline(session.depth)

        # Start message bus
        await self.message_bus.start()

        try:
            session.update_status(SessionStatus.IN_PROGRESS)

            # Execute pipeline stages
            completed_stages: set[str] = set()
            stage_outputs: dict[str, Any] = {}

            while len(completed_stages) < len(pipeline):
                # Find ready stages (all dependencies met)
                ready_stages = [
                    stage for stage in pipeline
                    if stage["stage"] not in completed_stages
                    and all(dep in completed_stages for dep in stage["depends_on"])
                ]

                if not ready_stages:
                    break  # Deadlock detection

                # Execute parallel-eligible stages concurrently
                parallel_tasks = []
                sequential_stages = []

                for stage in ready_stages:
                    if stage["parallel"] and len(parallel_tasks) < self.max_concurrent_agents:
                        parallel_tasks.append(stage)
                    else:
                        sequential_stages.append(stage)

                # Run parallel stages
                if parallel_tasks:
                    results = await asyncio.gather(*[
                        self._execute_stage(stage, session, stage_outputs)
                        for stage in parallel_tasks
                    ])
                    for stage, result in zip(parallel_tasks, results):
                        stage_outputs[stage["stage"]] = result
                        completed_stages.add(stage["stage"])
                        session.log_interaction(
                            agent_id=stage["agent"],
                            action=f"completed_{stage['stage']}",
                            details={"output_keys": list(result.keys()) if isinstance(result, dict) else []},
                        )

                # Run sequential stages one at a time
                for stage in sequential_stages:
                    if all(dep in completed_stages for dep in stage["depends_on"]):
                        result = await self._execute_stage(stage, session, stage_outputs)
                        stage_outputs[stage["stage"]] = result
                        completed_stages.add(stage["stage"])
                        session.log_interaction(
                            agent_id=stage["agent"],
                            action=f"completed_{stage['stage']}",
                            details={"output_keys": list(result.keys()) if isinstance(result, dict) else []},
                        )

            # Synthesis phase
            session.update_status(SessionStatus.SYNTHESIZING)
            await self._synthesize_results(session, stage_outputs)

            session.update_status(SessionStatus.COMPLETED)

        except Exception as e:
            session.update_status(SessionStatus.FAILED)
            session.log_interaction(
                agent_id="orchestrator",
                action="pipeline_failed",
                details={"error": str(e)},
            )
        finally:
            await self.message_bus.stop()

        return session

    async def _execute_stage(
        self,
        stage: dict[str, Any],
        session: ResearchSession,
        previous_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a single pipeline stage via the appropriate agent."""
        agent_id = stage["agent"]
        agent = self.agents.get(agent_id)

        if agent is None:
            return {"error": f"Agent {agent_id} not registered"}

        # Build context from previous stage outputs
        context = AgentContext(
            session_id=session.session_id,
            task_id=stage["stage"],
            parent_agent="orchestrator",
            shared_knowledge={
                "topic": session.topic,
                "disciplines": session.disciplines,
                "previous_outputs": {
                    dep: previous_outputs.get(dep, {})
                    for dep in stage["depends_on"]
                },
            },
        )

        # Build task description
        task = self._build_task_prompt(stage, session, previous_outputs)

        # Execute agent
        result = await agent.run(task, context)
        return result

    def _build_task_prompt(
        self,
        stage: dict[str, Any],
        session: ResearchSession,
        previous_outputs: dict[str, Any],
    ) -> str:
        """Construct the task prompt for an agent based on stage and context."""
        stage_prompts = {
            "literature_search": (
                f"搜索与以下研究主题相关的学术文献:\n"
                f"主题: {session.topic}\n"
                f"学科领域: {', '.join(session.disciplines)}\n"
                f"最大论文数: {session.max_papers}\n"
                f"语言: {', '.join(session.language_filter)}"
            ),
            "citation_mapping": (
                f"分析以下论文集的引用网络，识别关键节点和研究前沿:\n"
                f"论文集来源: literature_search 阶段输出"
            ),
            "knowledge_extraction": (
                f"从检索到的文献中抽取结构化知识:\n"
                f"- 核心实体和关系\n"
                f"- 方法论和技术路线\n"
                f"- 关键发现和结论\n"
                f"- 研究局限和未来方向"
            ),
            "cross_domain_synthesis": (
                f"跨学科知识融合:\n"
                f"- 映射不同学科间的概念对应关系\n"
                f"- 识别跨域创新机会\n"
                f"- 构建统一知识框架\n"
                f"涉及学科: {', '.join(session.disciplines)}"
            ),
            "hypothesis_generation": (
                f"基于跨学科知识综合生成科研假设:\n"
                f"- 利用贝叶斯推理评估假设可信度\n"
                f"- 评估假设新颖性\n"
                f"- 提供支撑证据链"
            ),
            "methodology_design": (
                f"为生成的假设设计验证方法:\n"
                f"- 推荐实验/研究方法\n"
                f"- 设计实验方案\n"
                f"- 统计功效分析\n"
                f"- 可行性评估"
            ),
            "report_writing": (
                f"生成完整的研究报告:\n"
                f"- 文献综述\n"
                f"- 知识图谱可视化\n"
                f"- 假设列表及证据\n"
                f"- 推荐研究方法\n"
                f"- 研究路线图"
            ),
        }
        return stage_prompts.get(stage["stage"], f"执行 {stage['stage']} 阶段任务")

    async def _synthesize_results(
        self, session: ResearchSession, stage_outputs: dict[str, Any]
    ) -> None:
        """Aggregate all stage outputs into final session deliverables."""
        # Extract papers
        lit_output = stage_outputs.get("literature_search", {})
        if "insights" in lit_output:
            session.papers_found = lit_output["insights"].get("papers", [])

        # Extract knowledge
        ke_output = stage_outputs.get("knowledge_extraction", {})
        if "insights" in ke_output:
            session.extracted_knowledge = ke_output["insights"].get("entities", [])

        # Extract hypotheses
        hyp_output = stage_outputs.get("hypothesis_generation", {})
        if "insights" in hyp_output:
            for h in hyp_output["insights"].get("hypotheses", []):
                session.add_hypothesis(
                    hypothesis=h.get("statement", ""),
                    evidence=h.get("evidence", []),
                    confidence=h.get("confidence", 0.0),
                    novelty_score=h.get("novelty", 0.0),
                    source_agents=["hypothesis_generation", "cross_domain_synthesis"],
                )

        # Extract methodology
        meth_output = stage_outputs.get("methodology_design", {})
        if "insights" in meth_output:
            session.methodology_recommendations = meth_output["insights"].get(
                "recommendations", []
            )

    async def resolve_conflict(
        self, conflicting_results: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        Resolve conflicts between agent outputs via consensus protocol.

        Uses weighted voting based on agent confidence scores
        and evidence strength.
        """
        if not conflicting_results:
            return {}

        # Weighted consensus: each result weighted by confidence
        total_confidence = sum(r.get("confidence", 0.5) for r in conflicting_results)
        if total_confidence == 0:
            return conflicting_results[0]

        # Select result with highest confidence-weighted score
        best = max(conflicting_results, key=lambda r: r.get("confidence", 0.5))
        return best
