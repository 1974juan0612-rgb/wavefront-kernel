import numpy as np
from typing import List, Optional, Tuple


class ValueEstimator:
    def __init__(self, config):
        self.config = config
        self.history: List[float] = []
        self.confidence_history: List[float] = []
        self.agreement_history: List[float] = []

    def record(self, score: float, confidence: Optional[float] = None,
               agreement: Optional[float] = None):
        self.history.append(score)
        if confidence is not None:
            self.confidence_history.append(confidence)
        if agreement is not None:
            self.agreement_history.append(agreement)

    def gradient(self, values: Optional[List[float]] = None) -> float:
        data = values if values is not None else self.history
        if len(data) < 2:
            return 1.0
        window = data[-self.config.value_window:]
        if len(window) < 2:
            return 1.0
        x = np.arange(len(window))
        slope = np.polyfit(x, window, 1)[0]
        return float(slope)

    def confidence_gradient(self) -> float:
        return self.gradient(self.confidence_history) if len(self.confidence_history) >= 2 else 1.0

    def agreement_gradient(self) -> float:
        return self.gradient(self.agreement_history) if len(self.agreement_history) >= 2 else 1.0

    def should_stop(self) -> Tuple[bool, dict]:
        if len(self.history) < self.config.value_window:
            return False, {}

        conf_grad = self.confidence_gradient()
        agree_grad = self.agreement_gradient()
        score_grad = self.gradient()

        d_confidence = conf_grad
        d_agreement = agree_grad

        if self.config.verbose:
            print(f"  [Value] d_confidence={d_confidence:.4f}  d_agreement={d_agreement:.4f}  "
                  f"d_score={score_grad:.4f}")

        reasons = {}
        if abs(d_confidence) < self.config.value_gradient_threshold:
            reasons["confidence_stalled"] = True
        if abs(d_agreement) < self.config.value_gradient_threshold:
            reasons["agreement_stalled"] = True

        should_stop = len(reasons) >= 2 or (
            len(reasons) >= 1 and abs(score_grad) < self.config.value_gradient_threshold * 2
        )

        return should_stop, reasons

    def best_response(self, responses_with_scores: List[tuple]) -> str:
        if not responses_with_scores:
            return ""
        return max(responses_with_scores, key=lambda x: x[1])[0]
