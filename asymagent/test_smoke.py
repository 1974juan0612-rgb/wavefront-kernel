import sys
sys.path.insert(0, r"C:\Users\famil\Desktop\p-np")

from asymagent.config import AgentConfig
from asymagent.agent.uncertainty import UncertaintyEstimator
from asymagent.agent.decision import DecisionPolicy
from asymagent.agent.value import ValueEstimator
from asymagent.agent.memory import DecisionMemory
from asymagent.agent.classifier import ExternalEvidenceClassifier
from asymagent.tools.search import WebSearchTool

config = AgentConfig(verbose=False)
print("Config OK")

estimator = UncertaintyEstimator(config)
result = estimator.estimate(
    responses=["La capital de Francia es París.", "La capital es París.", "París es la capital."],
    question="¿Cuál es la capital de Francia?"
)
print(f"Uncertainty: {result}")
assert 0 <= result["G"] <= 1
assert result["level"] in ("low", "medium", "high")

# Test external override
ext_result = estimator.estimate(
    responses=["No estoy seguro."],
    question="¿Cuál es el precio actual del petróleo?",
    external_override=0.9,
)
print(f"Override U_e: {ext_result['U_e']}")
assert ext_result["U_e"] == 0.9

decision = DecisionPolicy(config)
action = decision.decide(result)
print(f"Decision: {action}")
assert action in ("respond", "reason", "search")

# Test enhanced value estimator
valuer = ValueEstimator(config)
for c, a in [(0.6, 0.5), (0.7, 0.7), (0.72, 0.72), (0.73, 0.74), (0.74, 0.75)]:
    valuer.record(score=c, confidence=c, agreement=a)
print(f"Confidence gradient: {valuer.confidence_gradient():.4f}")
print(f"Agreement gradient: {valuer.agreement_gradient():.4f}")
should_stop, reasons = valuer.should_stop()
print(f"Should stop: {should_stop} reasons={reasons}")

# Test memory
memory = DecisionMemory(path=None)
memory.record(
    question="Test?",
    uncertainty=result,
    action="respond",
    round_num=1,
    outcome={"tokens": 50, "rounds": 1, "response_length": 20},
)
print(f"Memory entries: {len(memory.entries)}")
assert len(memory.entries) == 1

# Test search tool
search = WebSearchTool(max_results=2)
context = search.format_context("capital of France", max_chars=500)
print(f"Search context length: {len(context)} chars")

# Test classifier
class MyDummyLLM:
    @staticmethod
    def generate(messages, **kwargs):
        return '{"requires_external": 0.0, "reason": "factual", "explanation": "common knowledge"}'

classifier = ExternalEvidenceClassifier(MyDummyLLM())
cls_result = classifier.classify("¿Cuál es la capital de Francia?")
print(f"Classifier: {cls_result}")
assert 0 <= cls_result["requires_external"] <= 1

print()
print("ALL SMOKE TESTS PASSED!")
