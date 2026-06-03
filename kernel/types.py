from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


class EventType(Enum):
    FRONTIER_DISPATCHED = "FRONTIER_DISPATCHED"
    COMPENSATION_REQUESTED = "COMPENSATION_REQUESTED"
    FRONTIER_BARRIER_PASSED = "FRONTIER_BARRIER_PASSED"

    ACTION_STARTED = "ACTION_STARTED"
    ACTION_COMPLETED = "ACTION_COMPLETED"
    ACTION_FAILED = "ACTION_FAILED"
    COMPENSATION_COMPLETED = "COMPENSATION_COMPLETED"
    COMPENSATION_FAILED = "COMPENSATION_FAILED"

    WORKFLOW_STARTED = "WORKFLOW_STARTED"
    WORKFLOW_COMPLETED = "WORKFLOW_COMPLETED"
    WORKFLOW_FAILED = "WORKFLOW_FAILED"


class ActionStatus(Enum):
    PENDING = "PENDING"
    READY = "READY"
    DISPATCHED = "DISPATCHED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    COMPENSATED = "COMPENSATED"
    SKIPPED = "SKIPPED"


SNAPSHOT_SCHEMA_VERSION = 1


class KernelError(Exception):
    pass


class IllegalTransitionError(KernelError):
    pass


class ReferenceResolutionError(KernelError):
    pass


@dataclass(frozen=True)
class ActionRef:
    action_id: str
    priority: float


@dataclass(frozen=True)
class Frontier:
    frontier_id: str
    actions: List[ActionRef]
    created_at: int
    max_actions: int = 32


@dataclass(frozen=True)
class CompensationRequest:
    action_id: str
    reason: str


@dataclass(frozen=True)
class Event:
    event_id: str
    event_type: EventType
    frontier_id: Optional[str]
    timestamp: int
    payload: Dict[str, Any]

    @classmethod
    def new(cls, event_type: EventType, frontier_id: Optional[str] = None, **payload) -> "Event":
        return cls(
            event_id=uuid4().hex[:16],
            event_type=event_type,
            frontier_id=frontier_id,
            timestamp=__import__("time").time_ns() // 1_000_000,
            payload=payload,
        )
