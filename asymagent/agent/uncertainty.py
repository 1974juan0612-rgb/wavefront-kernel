import re
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

import numpy as np


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _jaccard_similarity(a: str, b: str) -> float:
    a_tokens = set(_normalize(a).split())
    b_tokens = set(_normalize(b).split())
    if not a_tokens and not b_tokens:
        return 1.0
    intersection = a_tokens & b_tokens
    union = a_tokens | b_tokens
    return len(intersection) / len(union)


def _numerical_agreement(responses: List[str]) -> Tuple[float, int]:
    nums = []
    for r in responses:
        matches = re.findall(r"-?\d+\.?\d*", r)
        if matches:
            nums.append(float(matches[-1]))
    if len(nums) < 2:
        return 0.0, 0

    if max(nums) == 0:
        return 1.0, len(nums)

    cv = np.std(nums) / (abs(np.mean(nums)) + 1e-9)
    agreement = 1.0 / (1.0 + cv)
    return agreement, len(nums)


class UncertaintyEstimator:
    def __init__(self, config):
        self.config = config

    def estimate(
        self,
        responses: List[str],
        logprobs_data: Optional[dict] = None,
        question: str = "",
        external_override: Optional[float] = None,
    ) -> dict:
        external_need = (
            external_override if external_override is not None
            else self._external_need(question)
        )
        raw = {
            "confidence": self._confidence_uncertainty(responses, logprobs_data),
            "inconsistency": self._inconsistency(responses),
            "external_need": external_need,
        }

        U_c = raw["confidence"]
        U_r = raw["inconsistency"]
        U_e = raw["external_need"]

        G = (
            self.config.alpha * U_c
            + self.config.beta * U_r
            + self.config.gamma * U_e
        )

        return {
            "G": round(G, 4),
            "U_c": round(U_c, 4),
            "U_r": round(U_r, 4),
            "U_e": round(U_e, 4),
            "level": self._classify(G),
        }

    def _confidence_uncertainty(
        self, responses: List[str], logprobs_data: Optional[dict] = None
    ) -> float:
        if logprobs_data is not None:
            avg_logprob = self._extract_avg_logprob(logprobs_data)
            if avg_logprob is not None:
                return float(np.clip(1.0 - np.exp(avg_logprob), 0.0, 1.0))

        agree, count = _numerical_agreement(responses)
        if count >= 2:
            return 1.0 - agree

        if len(responses) < 2:
            return 0.5

        similarities = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                similarities.append(_jaccard_similarity(responses[i], responses[j]))

        if similarities:
            mean_sim = np.mean(similarities)
            return float(np.clip(1.0 - mean_sim, 0.0, 1.0))
        return 0.5

    def _inconsistency(self, responses: List[str]) -> float:
        if len(responses) < 2:
            return 0.0

        distances = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                s = SequenceMatcher(None, _normalize(responses[i]), _normalize(responses[j]))
                distances.append(1.0 - s.ratio())

        if not distances:
            return 0.0
        return float(np.clip(np.mean(distances), 0.0, 1.0))

    def _external_need(self, question: str) -> float:
        q_lower = question.lower()
        score = 0.0

        real_time_patterns = [
            r"\b(actual|current|latest|recent|today|yesterday|tomorrow|ahora|recién|último)\b",
            r"\b(price|stock|weather|temperature|forecast|precio|cotización|clima|temperatura)\b",
            r"\b(election|poll|result|news|breaking|elección|noticia|resultado)\b",
            r"\b(time|date|year)\s+\d{4}\b",
            r"\b(rate|exchange|interest|tasa|cambio|interés)\b",
            r"\b(regulation|law|policy|normative|regulación|ley|norma)\b",
        ]

        for pattern in real_time_patterns:
            if re.search(pattern, q_lower):
                score += 0.25

        score = min(score, 1.0)
        return score

    def _classify(self, G: float) -> str:
        if G < self.config.low_threshold:
            return "low"
        elif G < self.config.high_threshold:
            return "medium"
        else:
            return "high"

    @staticmethod
    def _extract_avg_logprob(logprobs_data: dict) -> Optional[float]:
        try:
            tokens = logprobs_data.get("content", [])
            if not tokens:
                return None
            logprobs_list = [t.get("logprob", 0) for t in tokens if t.get("logprob") is not None]
            if not logprobs_list:
                return None
            return float(np.mean(logprobs_list))
        except Exception:
            return None
