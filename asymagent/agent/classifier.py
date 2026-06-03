import json
from typing import Optional


class ExternalEvidenceClassifier:
    PROMPT = """Analyze whether this question requires external/real-time information to answer correctly.

Question: {question}

Respond with ONLY a JSON object:
{{
    "requires_external": <0.0 to 1.0>,
    "reason": "<one word: temporal|geographical|regulatory|enterprise|historical|factual|mathematical|conceptual>",
    "explanation": "<brief reason>"
}}

Examples:
- "¿Cuánto es 2+2?" -> requires_external: 0.0, reason: "mathematical"
- "¿Precio del petróleo hoy?" -> requires_external: 0.95, reason: "temporal"
- "¿Capital de Francia?" -> requires_external: 0.0, reason: "factual"
- "¿Ley vigente en España?" -> requires_external: 0.8, reason: "regulatory"
- "¿Quién ganó las elecciones de 2024?" -> requires_external: 0.7, reason: "temporal"
"""

    def __init__(self, llm_client):
        self.llm = llm_client

    def classify(self, question: str) -> dict:
        try:
            messages = [
                {"role": "user", "content": self.PROMPT.format(question=question)},
            ]
            resp = self.llm.generate(messages, temperature=0.0, max_tokens=200)
            cleaned = resp.strip().strip("```json").strip("```").strip()
            data = json.loads(cleaned)
            return {
                "requires_external": float(data.get("requires_external", 0.0)),
                "reason": data.get("reason", "unknown"),
                "explanation": data.get("explanation", ""),
            }
        except Exception as e:
            return {"requires_external": 0.0, "reason": "error", "explanation": str(e)}
