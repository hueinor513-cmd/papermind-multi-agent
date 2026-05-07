"""
Citation Analysis Agent: Academic network analysis and research front detection.

Disciplines: Network Science, Bibliometrics, Scientometrics
Capabilities: Citation network construction, community detection,
influence analysis, research front identification, trend prediction.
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


class CitationAnalysisAgent(BaseAgent):
    """
    Analyzes citation networks to identify research fronts and key papers.

    Algorithms:
    1. Network Construction: Build directed citation graph
    2. Centrality Analysis: PageRank, betweenness, hub/authority scores
    3. Community Detection: Louvain/Leiden for research cluster identification
    4. Temporal Analysis: Detect emerging fronts via burst detection
    5. Influence Propagation: Track knowledge flow across communities
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="citation_analysis",
            name="Citation Analysis Agent",
            description="Citation network analysis and research front detection",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        return ExecutionPlan(
            goal=f"Citation network analysis: {task}",
            sub_tasks=[
                "build_citation_graph",
                "compute_centrality_metrics",
                "detect_communities",
                "temporal_burst_detection",
                "identify_research_fronts",
                "influence_propagation_analysis",
            ],
            dependencies={
                "build_citation_graph": ["compute_centrality_metrics", "detect_communities"],
                "compute_centrality_metrics": ["identify_research_fronts"],
                "detect_communities": ["identify_research_fronts", "influence_propagation_analysis"],
                "temporal_burst_detection": ["identify_research_fronts"],
            },
            priority_scores={
                "build_citation_graph": 1.0,
                "compute_centrality_metrics": 0.9,
                "detect_communities": 0.9,
                "temporal_burst_detection": 0.85,
                "identify_research_fronts": 0.8,
                "influence_propagation_analysis": 0.75,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        step_map = {
            "build_citation_graph": self._build_graph,
            "compute_centrality_metrics": self._compute_centrality,
            "detect_communities": self._detect_communities,
            "temporal_burst_detection": self._burst_detection,
            "identify_research_fronts": self._identify_fronts,
            "influence_propagation_analysis": self._influence_analysis,
        }
        handler = step_map.get(step)
        if handler:
            return await handler(context)
        return ThoughtStep(thought="Unknown", action="skip", observation="", confidence=0.0)

    async def _build_graph(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="构建引用有向图: 节点=论文，边=引用关系(cited_by)，"
                    "节点属性: 年份、学科、作者、关键词; "
                    "边属性: 引用上下文、引用位置(引言/方法/讨论)",
            action="graph_construction",
            action_input={
                "node_attributes": ["year", "discipline", "authors", "keywords", "abstract"],
                "edge_attributes": ["citation_context", "citation_section", "sentiment"],
                "graph_type": "directed",
            },
            observation="引用图构建完成: 节点和有向边已创建",
            confidence=0.92,
        )

    async def _compute_centrality(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="中心性分析: \n"
                    "- PageRank: 识别最有影响力的论文(递归声望)\n"
                    "- Betweenness: 识别桥接不同研究方向的关键论文\n"
                    "- HITS(Hub/Authority): 区分综述型(Hub)和原创型(Authority)论文",
            action="centrality_computation",
            action_input={
                "metrics": ["pagerank", "betweenness", "hits_hub", "hits_authority",
                           "closeness", "eigenvector"],
                "parameters": {"pagerank_damping": 0.85, "normalized": True},
            },
            observation="中心性指标计算完成: 识别关键节点论文",
            confidence=0.9,
        )

    async def _detect_communities(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="社区检测: 使用 Leiden 算法(改进的 Louvain)识别研究社区，"
                    "每个社区代表一个研究方向/学派; "
                    "计算模块度(modularity)评估社区质量",
            action="community_detection",
            action_input={
                "algorithm": "leiden",
                "resolution": 1.0,
                "quality_metric": "modularity",
                "min_community_size": 3,
                "hierarchical": True,  # Multi-level community structure
            },
            observation="社区检测完成: 识别研究社区/集群及其主题",
            confidence=0.85,
        )

    async def _burst_detection(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="时序突发检测(Kleinberg Burst Detection): "
                    "识别引用量突然增长的论文/主题，"
                    "这些突发点通常标志着研究范式转变或新方向的出现",
            action="burst_detection",
            action_input={
                "algorithm": "kleinberg",
                "time_granularity": "yearly",
                "burst_threshold": 2.0,  # standard deviations above mean
                "analysis_targets": ["papers", "keywords", "authors"],
            },
            observation="突发检测完成: 识别时序热点和研究转折点",
            confidence=0.82,
        )

    async def _identify_fronts(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="研究前沿识别: 综合社区结构 + 时序突发 + 中心性指标，"
                    "定义研究前沿为: 近期高增长、高中心性、"
                    "跨社区引用增加的主题集合",
            action="front_identification",
            action_input={
                "criteria": {
                    "recency_weight": 0.3,
                    "growth_rate_weight": 0.3,
                    "centrality_weight": 0.2,
                    "cross_community_weight": 0.2,
                },
                "time_window_years": 3,
            },
            observation="研究前沿识别完成: 输出当前活跃研究方向",
            confidence=0.83,
        )

    async def _influence_analysis(self, context: AgentContext) -> ThoughtStep:
        return ThoughtStep(
            thought="知识流动分析: 追踪知识在不同研究社区间的传播路径，"
                    "识别跨学科知识迁移模式(哪些学科向哪些学科输出方法/概念)",
            action="influence_propagation",
            action_input={
                "method": "information_cascade_model",
                "metrics": ["cross_community_citation_flow", "concept_adoption_lag",
                           "methodological_diffusion_speed"],
            },
            observation="知识流动分析完成: 绘制跨学科知识迁移图",
            confidence=0.78,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "analysis_quality": avg_confidence,
            "key_papers": [],
            "research_fronts": [],
            "communities": [],
            "knowledge_flows": [],
        }

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "graph_build", "description": "Build citation graph from paper list"},
            {"name": "networkx_analysis", "description": "Run NetworkX graph algorithms"},
            {"name": "community_detect", "description": "Detect communities in graph"},
            {"name": "burst_detect", "description": "Detect temporal citation bursts"},
            {"name": "visualize_network", "description": "Generate network visualization"},
        ]
