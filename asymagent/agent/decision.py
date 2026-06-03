from typing import Optional

from .ev_estimator import EVEstimator
from .policy_learner import PolicyLearner


CLASSIC_MAP = {
    "low": "respond",
    "medium": "reason",
    "high": "search",
}


class DecisionPolicy:
    def __init__(self, config):
        self.config = config
        self.policy_mode = "ev"
        self.ev_estimator = EVEstimator(config) if hasattr(config, "ev_estimator") or True else None
        self.policy_learner: Optional[PolicyLearner] = None

    def set_learner(self, learner: PolicyLearner):
        self.policy_learner = learner

    def decide(self, uncertainty: dict, round_num: int = 0,
               question: str = "", category: str = "") -> str:
        if round_num >= self.config.max_reasoning_rounds:
            return "respond"

        if self.policy_learner and self.policy_learner.model is not None:
            learned = self.policy_learner.predict(uncertainty, question, round_num)
            if learned:
                return learned

        if self.policy_mode == "ev":
            ev = self.ev_estimator.estimate(uncertainty, question, round_num)
            action = ev["best_action"]

            if action == "search" and uncertainty.get("U_e", 0) < 0.2:
                action = "reason"

            return action

        level = uncertainty["level"]
        if level == "high" and uncertainty.get("U_e", 0) > 0.5:
            return "search"

        return CLASSIC_MAP.get(level, "reason")
