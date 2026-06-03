from typing import Optional

from ..config import AgentConfig
from ..llm.client import LLMClient
from ..llm.local_client import LocalLLMClient
from ..tools.search import WebSearchTool
from .uncertainty import UncertaintyEstimator
from .classifier import ExternalEvidenceClassifier
from .decision import DecisionPolicy
from .value import ValueEstimator
from .memory import DecisionMemory


SYSTEM_PROMPT = """You are a precise, analytical assistant. Answer concisely and accurately."""

REASON_PROMPT = """{question}

Think step by step. Consider multiple angles. List your reasoning then give your final answer."""

SEARCH_CONTEXT_PROMPT = """Question: {question}

Here is information retrieved from the web:
{context}

Based on this information, answer the question concisely and accurately."""


class AsymAgent:
    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.llm = LocalLLMClient(self.config) if self.config.local else LLMClient(self.config)
        self.uncertainty = UncertaintyEstimator(self.config)
        self.decision = DecisionPolicy(self.config)
        self.value = ValueEstimator(self.config)
        self.search_tool = WebSearchTool() if self.config.use_web_search else None
        self.classifier = (
            ExternalEvidenceClassifier(self.llm) if self.config.use_llm_classifier else None
        )
        self.memory = (
            DecisionMemory(path=self.config.memory_path) if self.config.memory_path else None
        )

    def run(self, question: str, max_rounds: int = 10) -> dict:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        action_log = []
        all_responses = []
        round_num = 0
        response = ""
        search_attempts = 0

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"Question: {question}")
            print(f"{'='*60}")

        while round_num < max_rounds:
            round_num += 1
            if self.config.verbose:
                print(f"\n--- Round {round_num} ---")

            samples = self.llm.generate_n(messages, n=self.config.samples_per_round)
            valid_samples = [s for s in samples if s]
            all_responses.extend(valid_samples)

            if not valid_samples:
                if self.config.verbose:
                    print("  [WARN] No valid responses generated")
                break

            if self.classifier and round_num == 1:
                ext = self.classifier.classify(question)
                ext_need = ext["requires_external"]
            else:
                ext_need = None

            uncertainty = self.uncertainty.estimate(
                responses=valid_samples,
                question=question,
                external_override=ext_need,
            )

            if self.config.verbose:
                print(f"  Uncertainty: G={uncertainty['G']:.3f}  "
                      f"(U_c={uncertainty['U_c']:.3f}, "
                      f"U_r={uncertainty['U_r']:.3f}, "
                      f"U_e={uncertainty['U_e']:.3f})")
                if ext_need is not None:
                    print(f"  [Classifier] external={ext_need:.2f} reason={ext.get('reason','?')}")

            action = self.decision.decide(uncertainty, round_num=round_num)

            if self.config.verbose:
                print(f"  Action: {action}")

            action_log.append({
                "round": round_num,
                "action": action,
                "uncertainty": uncertainty,
            })

            if action == "respond":
                response = valid_samples[0]
                if self.config.verbose:
                    print(f"\n  Response: {response[:300]}...")
                break

            elif action == "reason":
                messages.append({"role": "assistant", "content": valid_samples[0]})
                messages.append({
                    "role": "user",
                    "content": f"Continue thinking. {REASON_PROMPT.format(question=question)}",
                })

            elif action == "search":
                if self.search_tool and search_attempts < self.config.max_search_rounds:
                    search_attempts += 1
                    if self.config.verbose:
                        print(f"  [Search] Fetching web results...")
                    context = self.search_tool.format_context(question)
                    if context:
                        messages.append({
                            "role": "user",
                            "content": SEARCH_CONTEXT_PROMPT.format(
                                question=question, context=context
                            ),
                        })
                        if self.config.verbose:
                            print(f"  [Search] Got {len(context)} chars of context")
                    else:
                        if self.config.verbose:
                            print(f"  [Search] No results, falling back to reason")
                        messages.append({"role": "assistant", "content": valid_samples[0]})
                        messages.append({
                            "role": "user",
                            "content": REASON_PROMPT.format(question=question),
                        })
                else:
                    messages.append({"role": "assistant", "content": valid_samples[0]})
                    messages.append({
                        "role": "user",
                        "content": SEARCH_CONTEXT_PROMPT.format(question=question, context=""),
                    })

            last_confidence = 1.0 - uncertainty.get("U_c", 0.5)
            last_agreement = 1.0 - uncertainty.get("U_r", 0.5)
            self.value.record(
                score=len(valid_samples[0].split()) / 100.0,
                confidence=last_confidence,
                agreement=last_agreement,
            )

            should_stop, reasons = self.value.should_stop()
            if should_stop and round_num >= 2:
                if self.config.verbose:
                    print(f"  [Value] Marginal gain below threshold. Stopping. {reasons}")
                response = self.value.best_response(
                    [(r, len(r.split())) for r in all_responses] if all_responses else []
                )
                if not response:
                    response = valid_samples[0] if valid_samples else ""
                break

        if not response:
            response = valid_samples[0] if valid_samples else ""
            if self.config.verbose:
                print(f"\n  [WARN] Max rounds reached or no response")

        total_tokens = sum(self.llm.count_tokens(m["content"]) for m in messages)

        result = {
            "question": question,
            "response": response,
            "rounds": round_num,
            "action_log": action_log,
            "total_tokens": total_tokens,
            "value_history": self.value.history,
            "search_attempts": search_attempts,
            "confidence_history": self.value.confidence_history,
            "agreement_history": self.value.agreement_history,
        }

        if self.memory:
            self.memory.record(
                question=question,
                uncertainty=uncertainty,
                action=action,
                round_num=round_num,
                outcome={
                    "tokens": total_tokens,
                    "rounds": round_num,
                    "response_length": len(response),
                },
            )

        return result
