"""Tests for agent execution and coordination."""

import asyncio
import pytest

from src.agents.paper_retrieval import PaperRetrievalAgent
from src.agents.knowledge_extraction import KnowledgeExtractionAgent
from src.agents.hypothesis_generation import HypothesisGenerationAgent
from src.agents.cross_domain_synthesis import CrossDomainSynthesisAgent
from src.core.agent_base import AgentContext
from src.core.message_bus import MessageBus


@pytest.fixture
def message_bus():
    return MessageBus()


@pytest.fixture
def context():
    return AgentContext(
        session_id="test-session",
        task_id="test-task",
        shared_knowledge={
            "topic": "Transformer在蛋白质结构预测中的应用",
            "disciplines": ["深度学习", "结构生物学"],
        },
    )


class TestPaperRetrievalAgent:
    """Test paper retrieval agent planning and execution."""

    @pytest.mark.asyncio
    async def test_plan_generation(self, message_bus, context):
        agent = PaperRetrievalAgent(message_bus=message_bus)
        plan = await agent.plan("search for relevant papers", context)

        assert plan.goal is not None
        assert len(plan.sub_tasks) > 0
        assert "analyze_query_intent" in plan.sub_tasks

    @pytest.mark.asyncio
    async def test_full_execution(self, message_bus, context):
        agent = PaperRetrievalAgent(message_bus=message_bus)
        result = await agent.run("search for papers on protein folding with transformers", context)

        assert result["agent_id"] == "paper_retrieval"
        assert "thought_chain" in result
        assert len(result["thought_chain"]) > 0
        assert "error" not in result

    def test_tools_available(self, message_bus):
        agent = PaperRetrievalAgent(message_bus=message_bus)
        tools = agent.get_tools()

        assert len(tools) >= 3
        tool_names = [t["name"] for t in tools]
        assert "arxiv_search" in tool_names
        assert "semantic_scholar_search" in tool_names


class TestKnowledgeExtractionAgent:
    """Test knowledge extraction pipeline."""

    @pytest.mark.asyncio
    async def test_extraction_pipeline(self, message_bus, context):
        agent = KnowledgeExtractionAgent(message_bus=message_bus)
        result = await agent.run("extract knowledge from retrieved papers", context)

        assert result["agent_id"] == "knowledge_extraction"
        assert "thought_chain" in result
        # Should have preprocessing, entity, relation, etc. steps
        assert len(result["thought_chain"]) >= 5

    @pytest.mark.asyncio
    async def test_plan_has_correct_dependencies(self, message_bus, context):
        agent = KnowledgeExtractionAgent(message_bus=message_bus)
        plan = await agent.plan("extract entities", context)

        # Entity recognition should depend on preprocessing
        assert "document_preprocessing" in plan.dependencies
        deps = plan.dependencies["document_preprocessing"]
        assert "entity_recognition" in deps


class TestHypothesisGenerationAgent:
    """Test hypothesis generation with Bayesian reasoning."""

    @pytest.mark.asyncio
    async def test_hypothesis_pipeline(self, message_bus, context):
        agent = HypothesisGenerationAgent(message_bus=message_bus)
        result = await agent.run("generate hypotheses from cross-domain knowledge", context)

        assert result["agent_id"] == "hypothesis_generation"
        assert len(result["thought_chain"]) >= 6

    @pytest.mark.asyncio
    async def test_reflection_quality(self, message_bus, context):
        agent = HypothesisGenerationAgent(message_bus=message_bus)
        result = await agent.run("generate hypotheses", context)

        assert "insights" in result
        assert "generation_quality" in result["insights"]


class TestCrossDomainSynthesis:
    """Test cross-domain knowledge synthesis."""

    @pytest.mark.asyncio
    async def test_synthesis_execution(self, message_bus, context):
        agent = CrossDomainSynthesisAgent(message_bus=message_bus)
        result = await agent.run("synthesize cross-domain knowledge", context)

        assert result["agent_id"] == "cross_domain_synthesis"
        assert "thought_chain" in result

    @pytest.mark.asyncio
    async def test_ontology_alignment_step(self, message_bus, context):
        agent = CrossDomainSynthesisAgent(message_bus=message_bus)
        step = await agent.execute_step("ontology_alignment", context)

        assert step.confidence > 0
        assert "本体对齐" in step.thought


class TestMultiAgentCoordination:
    """Test multi-agent coordination via message bus."""

    @pytest.mark.asyncio
    async def test_message_passing(self, message_bus):
        received = []

        async def handler(msg):
            received.append(msg)

        message_bus.subscribe("agent_b", handler)
        await message_bus.start()

        from src.core.message_bus import Message, MessageType
        await message_bus.publish(Message(
            sender_id="agent_a",
            receiver_id="agent_b",
            type=MessageType.KNOWLEDGE_SHARE,
            content="test knowledge",
        ))

        await asyncio.sleep(0.1)
        await message_bus.stop()

        assert len(received) == 1
        assert received[0].content == "test knowledge"

    @pytest.mark.asyncio
    async def test_broadcast(self, message_bus):
        received_a = []
        received_b = []

        async def handler_a(msg):
            received_a.append(msg)

        async def handler_b(msg):
            received_b.append(msg)

        message_bus.subscribe("agent_a", handler_a)
        message_bus.subscribe("agent_b", handler_b)
        await message_bus.start()

        from src.core.message_bus import Message, MessageType
        await message_bus.publish(Message(
            sender_id="orchestrator",
            receiver_id="*",
            type=MessageType.BROADCAST,
            content="broadcast message",
        ))

        await asyncio.sleep(0.1)
        await message_bus.stop()

        assert len(received_a) == 1
        assert len(received_b) == 1
