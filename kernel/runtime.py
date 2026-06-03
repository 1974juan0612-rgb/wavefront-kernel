from abc import ABC, abstractmethod
from typing import Any, Dict


class Runtime(ABC):
    @abstractmethod
    def execute(self, action_id: str) -> Dict[str, Any]:
        ...

    @abstractmethod
    def compensate(self, action_id: str, reason: str) -> None:
        ...
