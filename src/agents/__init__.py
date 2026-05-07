"""Specialized research agents."""

from src.agents.paper_retrieval import PaperRetrievalAgent
from src.agents.knowledge_extraction import KnowledgeExtractionAgent
from src.agents.cross_domain_synthesis import CrossDomainSynthesisAgent
from src.agents.hypothesis_generation import HypothesisGenerationAgent
from src.agents.methodology_advisor import MethodologyAdvisorAgent
from src.agents.citation_analysis import CitationAnalysisAgent
from src.agents.writing_assistant import WritingAssistantAgent
from src.agents.orchestrator import OrchestratorAgent

__all__ = [
    "PaperRetrievalAgent",
    "KnowledgeExtractionAgent",
    "CrossDomainSynthesisAgent",
    "HypothesisGenerationAgent",
    "MethodologyAdvisorAgent",
    "CitationAnalysisAgent",
    "WritingAssistantAgent",
    "OrchestratorAgent",
]
