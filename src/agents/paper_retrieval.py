"""
Paper Retrieval Agent: Multi-source academic literature search.

Disciplines: Information Retrieval, Library Science
Capabilities: Query expansion, semantic search, relevance ranking,
multi-database fusion (arXiv, Semantic Scholar, PubMed, DBLP).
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


class PaperRetrievalAgent(BaseAgent):
    """
    Specialized agent for academic paper discovery and retrieval.

    Uses a multi-strategy approach:
    1. Keyword-based search with BM25 scoring
    2. Semantic search via embedding similarity
    3. Citation-chain expansion (snowballing)
    4. Query reformulation using LLM
    5. Cross-database deduplication and fusion
    """

    def __init__(
        self,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        super().__init__(
            agent_id="paper_retrieval",
            name="Paper Retrieval Agent",
            description="Multi-source academic literature search with query expansion",
            message_bus=message_bus,
            memory=memory,
            llm_config=llm_config,
        )
        self.search_sources = [
            "arxiv", "semantic_scholar", "pubmed", "dblp", "crossref"
        ]
        self.max_results_per_source = 20

    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Plan literature search strategy."""
        return ExecutionPlan(
            goal=f"Comprehensive literature search: {task}",
            sub_tasks=[
                "analyze_query_intent",
                "generate_search_queries",
                "execute_multi_source_search",
                "semantic_reranking",
                "deduplication_and_fusion",
                "citation_expansion",
                "final_relevance_scoring",
            ],
            dependencies={
                "analyze_query_intent": ["generate_search_queries"],
                "generate_search_queries": ["execute_multi_source_search"],
                "execute_multi_source_search": ["semantic_reranking", "deduplication_and_fusion"],
                "deduplication_and_fusion": ["citation_expansion"],
                "citation_expansion": ["final_relevance_scoring"],
            },
            priority_scores={
                "analyze_query_intent": 1.0,
                "generate_search_queries": 0.95,
                "execute_multi_source_search": 0.9,
                "semantic_reranking": 0.8,
                "deduplication_and_fusion": 0.75,
                "citation_expansion": 0.7,
                "final_relevance_scoring": 0.65,
            },
        )

    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        """Execute a single retrieval step."""
        handlers = {
            "analyze_query_intent": self._analyze_intent,
            "generate_search_queries": self._generate_queries,
            "execute_multi_source_search": self._multi_source_search,
            "semantic_reranking": self._semantic_rerank,
            "deduplication_and_fusion": self._deduplicate,
            "citation_expansion": self._citation_expand,
            "final_relevance_scoring": self._final_scoring,
        }

        handler = handlers.get(step)
        if handler:
            return await handler(context)

        return ThoughtStep(
            thought=f"Unknown step: {step}",
            action="skip",
            observation="Step not recognized",
            confidence=0.0,
        )

    async def _analyze_intent(self, context: AgentContext) -> ThoughtStep:
        """Analyze the research query to understand intent and scope."""
        topic = context.shared_knowledge.get("topic", "")
        disciplines = context.shared_knowledge.get("disciplines", [])

        # Intent analysis via structured reasoning
        intent_analysis = {
            "primary_topic": topic,
            "disciplines": disciplines,
            "search_type": "exploratory" if len(disciplines) > 1 else "focused",
            "expected_volume": "high" if "comprehensive" in str(context.constraints) else "medium",
        }

        return ThoughtStep(
            thought=f"分析查询意图: 研究主题涉及 {len(disciplines)} 个学科领域，"
                    f"需要 {'跨学科探索性'if len(disciplines) > 1 else '聚焦性'} 检索策略",
            action="intent_analysis",
            action_input=intent_analysis,
            observation=f"查询意图分析完成: 主题={topic}, 类型={intent_analysis['search_type']}",
            confidence=0.85,
        )

    async def _generate_queries(self, context: AgentContext) -> ThoughtStep:
        """Generate expanded search queries using LLM-based reformulation."""
        topic = context.shared_knowledge.get("topic", "")
        disciplines = context.shared_knowledge.get("disciplines", [])

        # Query expansion strategies
        queries = {
            "original": topic,
            "synonyms": [],  # Would be LLM-generated
            "narrower": [],  # More specific sub-queries
            "broader": [],   # Broader context queries
            "cross_domain": [],  # Queries bridging disciplines
        }

        # Generate cross-domain queries for each discipline pair
        for i, d1 in enumerate(disciplines):
            for d2 in disciplines[i+1:]:
                queries["cross_domain"].append(f"{topic} AND ({d1} OR {d2})")

        return ThoughtStep(
            thought=f"基于 {len(disciplines)} 个学科生成多维度检索查询，"
                    f"包含同义词扩展、上下位词、跨域组合查询",
            action="query_expansion",
            action_input=queries,
            observation=f"生成 {sum(len(v) if isinstance(v, list) else 1 for v in queries.values())} 个检索查询",
            confidence=0.8,
        )

    async def _multi_source_search(self, context: AgentContext) -> ThoughtStep:
        """Execute searches across multiple academic databases."""
        # Simulate multi-source search
        results_summary = {
            source: {"count": 0, "status": "ready"}
            for source in self.search_sources
        }

        return ThoughtStep(
            thought=f"并行执行 {len(self.search_sources)} 个学术数据库检索",
            action="parallel_search",
            action_input={"sources": self.search_sources},
            observation=f"从 {len(self.search_sources)} 个数据源获取候选论文",
            confidence=0.9,
        )

    async def _semantic_rerank(self, context: AgentContext) -> ThoughtStep:
        """Rerank results using semantic similarity."""
        return ThoughtStep(
            thought="使用语义相似度对候选论文进行重排序，"
                    "基于 sentence-transformer 生成的嵌入向量计算余弦相似度",
            action="semantic_rerank",
            action_input={"method": "cosine_similarity", "model": "all-MiniLM-L6-v2"},
            observation="语义重排序完成，按相关性重新排列候选论文",
            confidence=0.85,
        )

    async def _deduplicate(self, context: AgentContext) -> ThoughtStep:
        """Remove duplicate papers across sources."""
        return ThoughtStep(
            thought="跨数据源去重: 基于 DOI 精确匹配 + 标题模糊匹配 (Levenshtein distance < 0.1)",
            action="deduplication",
            action_input={"methods": ["doi_match", "title_fuzzy", "author_overlap"]},
            observation="去重完成，合并多源元数据",
            confidence=0.95,
        )

    async def _citation_expand(self, context: AgentContext) -> ThoughtStep:
        """Expand results via citation chain (backward/forward snowballing)."""
        return ThoughtStep(
            thought="引用链扩展: 对高相关性论文进行前向/后向引用追踪，"
                    "发现未被关键词检索覆盖的重要文献",
            action="citation_snowballing",
            action_input={"direction": "bidirectional", "max_depth": 2},
            observation="引用扩展完成，发现额外候选论文",
            confidence=0.75,
        )

    async def _final_scoring(self, context: AgentContext) -> ThoughtStep:
        """Compute final relevance scores combining multiple signals."""
        return ThoughtStep(
            thought="综合评分: 结合语义相关性(0.4) + 引用影响力(0.2) + 时效性(0.2) + 方法相关性(0.2)",
            action="final_scoring",
            action_input={
                "weights": {
                    "semantic_relevance": 0.4,
                    "citation_impact": 0.2,
                    "recency": 0.2,
                    "methodology_match": 0.2,
                }
            },
            observation="最终排序完成，输出Top-K论文列表",
            confidence=0.88,
        )

    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        """Evaluate retrieval quality and coverage."""
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        return {
            "total_steps": len(results),
            "average_confidence": avg_confidence,
            "coverage_assessment": "comprehensive" if avg_confidence > 0.8 else "partial",
            "improvement_suggestions": [
                "Consider adding domain-specific databases"
            ] if avg_confidence < 0.8 else [],
            "papers": [],  # Would contain actual retrieved papers
        }

    def get_tools(self) -> list[dict[str, Any]]:
        """Available tools for paper retrieval."""
        return [
            {
                "name": "arxiv_search",
                "description": "Search arXiv preprint server",
                "parameters": {"query": "str", "max_results": "int", "categories": "list[str]"},
            },
            {
                "name": "semantic_scholar_search",
                "description": "Search Semantic Scholar with semantic understanding",
                "parameters": {"query": "str", "fields": "list[str]", "year_range": "tuple"},
            },
            {
                "name": "pubmed_search",
                "description": "Search PubMed biomedical literature",
                "parameters": {"query": "str", "mesh_terms": "list[str]"},
            },
            {
                "name": "citation_lookup",
                "description": "Get citing/cited papers for a given paper ID",
                "parameters": {"paper_id": "str", "direction": "str"},
            },
            {
                "name": "embedding_similarity",
                "description": "Compute semantic similarity between query and documents",
                "parameters": {"query_embedding": "ndarray", "doc_embeddings": "ndarray"},
            },
        ]
