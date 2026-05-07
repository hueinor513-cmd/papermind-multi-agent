"""
Base Agent class with ReAct + Plan-and-Execute hybrid architecture.

This module defines the foundational abstraction for all specialized agents.
Each agent follows a Think-Act-Observe loop with hierarchical planning.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel

from src.core.memory import AgentMemory, MemoryEntry
from src.core.message_bus import Message, MessageBus, MessageType


class AgentState(str, Enum):
    """Agent lifecycle states."""
    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    WAITING = "waiting"
    REFLECTING = "reflecting"
    ERROR = "error"
    COMPLETED = "completed"


class ThoughtStep(BaseModel):
    """A single step in the agent's reasoning chain."""
    step_id: str = ""
    thought: str = ""
    action: str = ""
    action_input: dict[str, Any] = {}
    observation: str = ""
    confidence: float = 0.0
    timestamp: datetime = datetime.now()

    def model_post_init(self, __context: Any) -> None:
        if not self.step_id:
            self.step_id = str(uuid.uuid4())[:8]


class ExecutionPlan(BaseModel):
    """Hierarchical execution plan with sub-tasks."""
    plan_id: str = ""
    goal: str = ""
    sub_tasks: list[str] = []
    dependencies: dict[str, list[str]] = {}  # task_id -> [dependent_task_ids]
    priority_scores: dict[str, float] = {}
    estimated_complexity: float = 0.0

    def model_post_init(self, __context: Any) -> None:
        if not self.plan_id:
            self.plan_id = str(uuid.uuid4())[:8]


@dataclass
class AgentContext:
    """Runtime context for agent execution."""
    session_id: str = ""
    task_id: str = ""
    parent_agent: Optional[str] = None
    shared_knowledge: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, Any] = field(default_factory=dict)
    max_iterations: int = 10
    timeout_seconds: float = 120.0


class BaseAgent(ABC):
    """
    Abstract base class for all PaperMind agents.

    Implements the ReAct (Reasoning + Acting) paradigm with
    Plan-and-Execute hierarchical task decomposition.

    Architecture:
    1. Receive task from Orchestrator via MessageBus
    2. Plan: Decompose into sub-tasks with dependency graph
    3. Execute: ReAct loop for each sub-task
    4. Reflect: Evaluate results and update beliefs
    5. Report: Send results back via MessageBus
    """

    def __init__(
        self,
        agent_id: str,
        name: str,
        description: str,
        message_bus: MessageBus,
        memory: Optional[AgentMemory] = None,
        llm_config: Optional[dict[str, Any]] = None,
    ):
        self.agent_id = agent_id
        self.name = name
        self.description = description
        self.message_bus = message_bus
        self.memory = memory or AgentMemory(agent_id=agent_id)
        self.llm_config = llm_config or {}

        self.state = AgentState.IDLE
        self.thought_chain: list[ThoughtStep] = []
        self.current_plan: Optional[ExecutionPlan] = None
        self._iteration_count = 0

        # Register with message bus
        self.message_bus.subscribe(self.agent_id, self._handle_message)

    @abstractmethod
    async def plan(self, task: str, context: AgentContext) -> ExecutionPlan:
        """Decompose task into executable sub-tasks with dependency graph."""
        ...

    @abstractmethod
    async def execute_step(self, step: str, context: AgentContext) -> ThoughtStep:
        """Execute a single reasoning step (Think-Act-Observe)."""
        ...

    @abstractmethod
    async def reflect(self, results: list[ThoughtStep]) -> dict[str, Any]:
        """Evaluate execution results and extract insights."""
        ...

    @abstractmethod
    def get_tools(self) -> list[dict[str, Any]]:
        """Return available tools for this agent."""
        ...

    async def run(self, task: str, context: AgentContext) -> dict[str, Any]:
        """
        Main execution loop: Plan -> Execute -> Reflect.

        Uses hierarchical planning with ReAct-style step execution.
        Supports early termination, backtracking, and dynamic re-planning.
        """
        self.state = AgentState.PLANNING
        self._iteration_count = 0
        self.thought_chain = []

        try:
            # Phase 1: Plan
            self.current_plan = await self.plan(task, context)
            self.state = AgentState.EXECUTING

            # Phase 2: Execute sub-tasks respecting dependencies
            execution_order = self._topological_sort(self.current_plan)
            results: list[ThoughtStep] = []

            for sub_task in execution_order:
                if self._iteration_count >= context.max_iterations:
                    break

                step_result = await self.execute_step(sub_task, context)
                results.append(step_result)
                self.thought_chain.append(step_result)
                self._iteration_count += 1

                # Store in memory
                self.memory.add(MemoryEntry(
                    content=step_result.observation,
                    metadata={"task": sub_task, "confidence": step_result.confidence},
                    entry_type="observation",
                ))

                # Check if re-planning needed
                if step_result.confidence < 0.3:
                    self.state = AgentState.PLANNING
                    self.current_plan = await self.plan(
                        f"Re-plan after low confidence on: {sub_task}", context
                    )
                    execution_order = self._topological_sort(self.current_plan)
                    self.state = AgentState.EXECUTING

            # Phase 3: Reflect
            self.state = AgentState.REFLECTING
            insights = await self.reflect(results)

            self.state = AgentState.COMPLETED
            return {
                "agent_id": self.agent_id,
                "task": task,
                "plan": self.current_plan.model_dump() if self.current_plan else None,
                "thought_chain": [s.model_dump() for s in self.thought_chain],
                "insights": insights,
                "iterations": self._iteration_count,
            }

        except Exception as e:
            self.state = AgentState.ERROR
            return {
                "agent_id": self.agent_id,
                "task": task,
                "error": str(e),
                "thought_chain": [s.model_dump() for s in self.thought_chain],
            }

    def _topological_sort(self, plan: ExecutionPlan) -> list[str]:
        """Sort sub-tasks by dependency order using Kahn's algorithm."""
        if not plan.dependencies:
            # Sort by priority if no explicit dependencies
            return sorted(
                plan.sub_tasks,
                key=lambda t: plan.priority_scores.get(t, 0.5),
                reverse=True,
            )

        in_degree: dict[str, int] = {task: 0 for task in plan.sub_tasks}
        for task, deps in plan.dependencies.items():
            for dep in deps:
                if dep in in_degree:
                    in_degree[dep] += 1

        queue = [t for t in plan.sub_tasks if in_degree[t] == 0]
        result = []

        while queue:
            queue.sort(key=lambda t: plan.priority_scores.get(t, 0.5), reverse=True)
            current = queue.pop(0)
            result.append(current)

            if current in plan.dependencies:
                for neighbor in plan.dependencies[current]:
                    if neighbor in in_degree:
                        in_degree[neighbor] -= 1
                        if in_degree[neighbor] == 0:
                            queue.append(neighbor)

        return result

    async def _handle_message(self, message: Message) -> None:
        """Handle incoming messages from other agents via MessageBus."""
        if message.type == MessageType.TASK_ASSIGNMENT:
            context = AgentContext(
                session_id=message.metadata.get("session_id", ""),
                task_id=message.message_id,
                parent_agent=message.sender_id,
            )
            result = await self.run(message.content, context)

            # Send result back
            await self.message_bus.publish(Message(
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                type=MessageType.TASK_RESULT,
                content=str(result),
                metadata={"task_id": message.message_id},
            ))

        elif message.type == MessageType.KNOWLEDGE_SHARE:
            # Store shared knowledge in memory
            self.memory.add(MemoryEntry(
                content=message.content,
                metadata={"from": message.sender_id},
                entry_type="shared_knowledge",
            ))

    async def send_to(self, target_agent_id: str, content: str, msg_type: MessageType = MessageType.KNOWLEDGE_SHARE) -> None:
        """Send a message to another agent."""
        await self.message_bus.publish(Message(
            sender_id=self.agent_id,
            receiver_id=target_agent_id,
            type=msg_type,
            content=content,
        ))

    def get_state_summary(self) -> dict[str, Any]:
        """Get current agent state for monitoring."""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "state": self.state.value,
            "iterations": self._iteration_count,
            "memory_size": len(self.memory),
            "thought_chain_length": len(self.thought_chain),
        }
