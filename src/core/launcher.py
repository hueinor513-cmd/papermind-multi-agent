"""
System launcher: Initialize and start the multi-agent research platform.

Handles agent registration, configuration loading, and lifecycle management.
"""

from __future__ import annotations

import asyncio
import sys
from typing import Any, Optional

import yaml

from src.agents.citation_analysis import CitationAnalysisAgent
from src.agents.cross_domain_synthesis import CrossDomainSynthesisAgent
from src.agents.hypothesis_generation import HypothesisGenerationAgent
from src.agents.knowledge_extraction import KnowledgeExtractionAgent
from src.agents.methodology_advisor import MethodologyAdvisorAgent
from src.agents.orchestrator import OrchestratorAgent
from src.agents.paper_retrieval import PaperRetrievalAgent
from src.agents.writing_assistant import WritingAssistantAgent
from src.core.message_bus import MessageBus
from src.core.orchestrator import Orchestrator
from src.core.session import ResearchDepth, ResearchSession


class PaperMindLauncher:
    """
    Main entry point for the PaperMind multi-agent system.

    Initializes all agents, configures communication channels,
    and provides the interface for executing research sessions.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.message_bus = MessageBus()
        self.orchestrator: Optional[Orchestrator] = None
        self.agents: dict[str, Any] = {}

    def _load_config(self, config_path: Optional[str]) -> dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path:
            try:
                with open(config_path, "r") as f:
                    return yaml.safe_load(f)
            except FileNotFoundError:
                pass
        return self._default_config()

    def _default_config(self) -> dict[str, Any]:
        """Default configuration."""
        return {
            "llm": {
                "model": "mimo-7b",
                "api_base": "http://localhost:8000/v1",
                "temperature": 0.7,
                "max_tokens": 4096,
            },
            "agents": {
                "max_concurrent": 4,
                "timeout_seconds": 120,
                "max_iterations": 10,
            },
            "knowledge_graph": {
                "backend": "memory",  # or "neo4j"
                "neo4j_uri": "bolt://localhost:7687",
            },
            "vector_db": {
                "backend": "faiss",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dim": 384,
            },
            "search": {
                "sources": ["arxiv", "semantic_scholar", "pubmed"],
                "max_results_per_source": 20,
            },
        }

    def initialize(self) -> None:
        """Initialize all agents and the orchestrator."""
        llm_config = self.config.get("llm", {})

        # Create specialized agents
        self.agents = {
            "paper_retrieval": PaperRetrievalAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "knowledge_extraction": KnowledgeExtractionAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "cross_domain_synthesis": CrossDomainSynthesisAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "hypothesis_generation": HypothesisGenerationAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "methodology_advisor": MethodologyAdvisorAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "citation_analysis": CitationAnalysisAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "writing_assistant": WritingAssistantAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
            "orchestrator_agent": OrchestratorAgent(
                message_bus=self.message_bus, llm_config=llm_config
            ),
        }

        # Create orchestrator (the coordination layer, not the agent)
        self.orchestrator = Orchestrator(
            message_bus=self.message_bus,
            agents=self.agents,
            max_concurrent_agents=self.config["agents"]["max_concurrent"],
        )

        print(f"[PaperMind] Initialized {len(self.agents)} agents")
        for agent_id, agent in self.agents.items():
            print(f"  - {agent.name} ({agent_id})")

    async def run_research(
        self,
        topic: str,
        disciplines: list[str],
        depth: str = "standard",
        **kwargs: Any,
    ) -> ResearchSession:
        """
        Execute a complete research session.

        Args:
            topic: Research question or topic
            disciplines: List of relevant academic disciplines
            depth: Research depth (quick/standard/comprehensive/exhaustive)
            **kwargs: Additional session parameters

        Returns:
            Completed ResearchSession with all findings
        """
        if not self.orchestrator:
            self.initialize()

        session = ResearchSession(
            topic=topic,
            disciplines=disciplines,
            depth=ResearchDepth(depth),
            max_papers=kwargs.get("max_papers", 50),
            language_filter=kwargs.get("languages", ["en", "zh"]),
            focus_keywords=kwargs.get("focus_keywords", []),
        )

        print(f"\n[PaperMind] Starting research session: {session.session_id}")
        print(f"  Topic: {topic}")
        print(f"  Disciplines: {', '.join(disciplines)}")
        print(f"  Depth: {depth}")
        print()

        result = await self.orchestrator.execute(session)

        print(f"\n[PaperMind] Session completed: {result.status.value}")
        progress = result.get_progress_summary()
        print(f"  Papers found: {progress['papers_found']}")
        print(f"  Hypotheses generated: {progress['hypotheses_generated']}")
        print(f"  Total interactions: {progress['total_interactions']}")
        print(f"  Elapsed time: {progress['elapsed_time']:.1f}s")

        return result


def main():
    """CLI entry point."""
    launcher = PaperMindLauncher()
    launcher.initialize()

    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        topic = "Transformer架构在蛋白质结构预测中的迁移学习效果"

    result = asyncio.run(launcher.run_research(
        topic=topic,
        disciplines=["深度学习", "结构生物学", "计算化学"],
        depth="standard",
    ))

    print(f"\nFinal result: {result.to_dict()}")


if __name__ == "__main__":
    main()
