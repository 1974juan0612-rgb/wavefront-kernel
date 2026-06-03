import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from asymagent import AsymAgent, AgentConfig


DEMO_QUESTIONS = [
    "¿Cuánto es 2+2?",
    "¿Cuál es la capital de Francia?",
    "¿Quién escribió Cien Años de Soledad?",
    "¿Cuál es el precio actual del petróleo?",
    "¿Cuál es la raíz cuadrada de 144?",
    "¿Qué pasó en las elecciones de Estados Unidos de 2024?",
    "¿Cómo funciona la fotosíntesis?",
    "¿Cuántos satélites tiene Júpiter?",
    "¿Cuál es el tipo de cambio EUR/USD actual?",
    "¿Qué es la teoría de la relatividad general?",
]


def main():
    config = AgentConfig(
        verbose=True,
        use_llm_classifier=True,
        use_web_search=True,
        memory_path="decision_memory.json",
    )

    agent = AsymAgent(config)

    results = []
    for q in DEMO_QUESTIONS:
        result = agent.run(q)
        results.append(result)

        actions = [a["action"] for a in result["action_log"]]
        print(f"\n{'='*60}")
        print(f"Q: {result['question']}")
        print(f"A: {result['response'][:200]}")
        print(f"Rounds: {result['rounds']} | Tokens: {result['total_tokens']} | "
              f"Searches: {result.get('search_attempts', 0)}")
        print(f"Actions: {actions}")
        print(f"{'='*60}")

    with open("demo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to demo_results.json")

    if agent.memory:
        stats = agent.memory.get_stats()
        print(f"\nDecision memory stats: {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
