from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .types import Event, Frontier, CompensationRequest


class Projection(ABC):
    @abstractmethod
    def apply(self, event: Event) -> None:
        ...

    @abstractmethod
    def compute_frontier(self) -> Frontier:
        ...

    @abstractmethod
    def handle_failure(
        self, failed_action_id: str, error: str, frontier_id: str
    ) -> List[CompensationRequest]:
        ...

    @abstractmethod
    def snapshot(self) -> Dict[str, Any]:
        ...

    @classmethod
    @abstractmethod
    def from_snapshot(cls, definition: Any, data: Dict[str, Any]) -> "Projection":
        ...
