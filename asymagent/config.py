from dataclasses import dataclass
from typing import Optional


@dataclass
class AgentConfig:
    llm_model: str = "gpt-4o-mini"
    llm_provider: Optional[str] = None
    api_key: Optional[str] = None
    api_base: Optional[str] = None

    temperature: float = 0.7
    max_tokens: int = 2048

    num_samples: int = 4
    samples_per_round: int = 3

    alpha: float = 0.4
    beta: float = 0.4
    gamma: float = 0.2

    low_threshold: float = 0.3
    high_threshold: float = 0.7

    max_reasoning_rounds: int = 5
    max_search_rounds: int = 3

    value_window: int = 3
    value_gradient_threshold: float = 0.05

    use_llm_classifier: bool = True
    use_web_search: bool = True
    memory_path: Optional[str] = "decision_memory.json"
    benchmark_mode: bool = False
    local: bool = False

    verbose: bool = True

    @classmethod
    def from_dict(cls, d: dict):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
