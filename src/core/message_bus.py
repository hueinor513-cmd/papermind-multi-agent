"""
Asynchronous message bus for inter-agent communication.

Supports pub/sub patterns, point-to-point messaging, and broadcast.
Uses Redis as backend in production, in-memory for development.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Coroutine, Optional


class MessageType(str, Enum):
    """Types of inter-agent messages."""
    TASK_ASSIGNMENT = "task_assignment"
    TASK_RESULT = "task_result"
    KNOWLEDGE_SHARE = "knowledge_share"
    QUERY = "query"
    QUERY_RESPONSE = "query_response"
    STATUS_UPDATE = "status_update"
    CONFLICT_REPORT = "conflict_report"
    CONSENSUS_REQUEST = "consensus_request"
    CONSENSUS_VOTE = "consensus_vote"
    BROADCAST = "broadcast"


class MessagePriority(int, Enum):
    """Message priority levels for queue ordering."""
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3


@dataclass
class Message:
    """Inter-agent communication unit."""
    sender_id: str
    receiver_id: str  # Use "*" for broadcast
    type: MessageType
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    priority: MessagePriority = MessagePriority.NORMAL
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    reply_to: Optional[str] = None  # For conversation threading
    ttl_seconds: float = 300.0  # Time-to-live


MessageHandler = Callable[[Message], Coroutine[Any, Any, None]]


class MessageBus:
    """
    In-memory message bus with async pub/sub and priority queuing.

    Features:
    - Topic-based subscription (agent_id as topic)
    - Broadcast support (receiver_id = "*")
    - Priority queue for message ordering
    - Message history for replay/debugging
    - Dead letter queue for undelivered messages
    """

    def __init__(self, max_history: int = 1000):
        self._subscribers: dict[str, list[MessageHandler]] = defaultdict(list)
        self._broadcast_subscribers: list[MessageHandler] = []
        self._message_queue: asyncio.PriorityQueue[tuple[int, float, Message]] = (
            asyncio.PriorityQueue()
        )
        self._history: list[Message] = []
        self._dead_letters: list[Message] = []
        self._max_history = max_history
        self._running = False
        self._processing_task: Optional[asyncio.Task] = None

    def subscribe(self, agent_id: str, handler: MessageHandler) -> None:
        """Subscribe to messages directed at a specific agent."""
        self._subscribers[agent_id].append(handler)

    def subscribe_broadcast(self, handler: MessageHandler) -> None:
        """Subscribe to all broadcast messages."""
        self._broadcast_subscribers.append(handler)

    def unsubscribe(self, agent_id: str, handler: MessageHandler) -> None:
        """Remove a subscription."""
        if agent_id in self._subscribers:
            self._subscribers[agent_id] = [
                h for h in self._subscribers[agent_id] if h != handler
            ]

    async def publish(self, message: Message) -> None:
        """Publish a message to the bus."""
        await self._message_queue.put(
            (message.priority.value, message.timestamp.timestamp(), message)
        )
        self._history.append(message)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

    async def start(self) -> None:
        """Start the message processing loop."""
        self._running = True
        self._processing_task = asyncio.create_task(self._process_loop())

    async def stop(self) -> None:
        """Stop the message processing loop."""
        self._running = False
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass

    async def _process_loop(self) -> None:
        """Main message processing loop with priority ordering."""
        while self._running:
            try:
                priority, timestamp, message = await asyncio.wait_for(
                    self._message_queue.get(), timeout=1.0
                )
                await self._deliver(message)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def _deliver(self, message: Message) -> None:
        """Deliver message to appropriate handlers."""
        delivered = False

        if message.receiver_id == "*":
            # Broadcast
            for handler in self._broadcast_subscribers:
                try:
                    await handler(message)
                    delivered = True
                except Exception:
                    pass
            # Also deliver to all subscribers
            for handlers in self._subscribers.values():
                for handler in handlers:
                    try:
                        await handler(message)
                        delivered = True
                    except Exception:
                        pass
        else:
            # Point-to-point
            handlers = self._subscribers.get(message.receiver_id, [])
            for handler in handlers:
                try:
                    await handler(message)
                    delivered = True
                except Exception:
                    pass

        if not delivered:
            self._dead_letters.append(message)

    def get_history(
        self,
        agent_id: Optional[str] = None,
        msg_type: Optional[MessageType] = None,
        limit: int = 50,
    ) -> list[Message]:
        """Retrieve message history with optional filtering."""
        filtered = self._history
        if agent_id:
            filtered = [
                m for m in filtered
                if m.sender_id == agent_id or m.receiver_id == agent_id
            ]
        if msg_type:
            filtered = [m for m in filtered if m.type == msg_type]
        return filtered[-limit:]

    def get_dead_letters(self) -> list[Message]:
        """Get undelivered messages for debugging."""
        return self._dead_letters.copy()

    @property
    def pending_count(self) -> int:
        """Number of messages waiting to be processed."""
        return self._message_queue.qsize()
