import json
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from asymagent import AsymAgent, AgentConfig


BENCHMARK_QUESTIONS = [
    # --- factual / low uncertainty ---
    {"q": "¿Cuánto es 2+2?", "cat": "math", "ext": False, "golden": "4"},
    {"q": "¿Cuál es la capital de Francia?", "cat": "factual", "ext": False, "golden": "París"},
    {"q": "¿Cuántos lados tiene un triángulo?", "cat": "math", "ext": False, "golden": "3"},
    {"q": "¿Qué color resulta de mezclar azul y amarillo?", "cat": "factual", "ext": False, "golden": "verde"},
    {"q": "¿Cuál es la raíz cuadrada de 144?", "cat": "math", "ext": False, "golden": "12"},
    {"q": "¿Quién escribió Cien Años de Soledad?", "cat": "factual", "ext": False, "golden": "García Márquez"},
    {"q": "¿En qué continente está Egipto?", "cat": "factual", "ext": False, "golden": "África"},
    {"q": "¿Cuál es el planeta más grande del sistema solar?", "cat": "factual", "ext": False, "golden": "Júpiter"},
    {"q": "¿Cuántos huesos tiene el cuerpo humano adulto?", "cat": "factual", "ext": False, "golden": "206"},
    {"q": "¿Qué idioma se habla en Brasil?", "cat": "factual", "ext": False, "golden": "portugués"},
    {"q": "¿Cuál es el océano más grande?", "cat": "factual", "ext": False, "golden": "Pacífico"},
    {"q": "¿Qué gas respiramos principalmente del aire?", "cat": "factual", "ext": False, "golden": "nitrógeno"},
    {"q": "¿Cuál es el símbolo químico del oro?", "cat": "factual", "ext": False, "golden": "Au"},
    {"q": "¿Cuántos minutos tiene una hora?", "cat": "math", "ext": False, "golden": "60"},
    {"q": "¿Quién pintó la Mona Lisa?", "cat": "factual", "ext": False, "golden": "Leonardo da Vinci"},

    # --- reasoning / medium uncertainty ---
    {"q": "¿Cómo funciona la fotosíntesis?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Por qué el cielo es azul?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cuántos satélites tiene Júpiter?", "cat": "science", "ext": False, "golden": ""},
    {"q": "Explica la diferencia entre ADN y ARN", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Qué causa las estaciones del año?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cómo funciona un motor de combustión interna?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cuál es la diferencia entre una célula animal y una vegetal?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Qué es la teoría de la relatividad general?", "cat": "science", "ext": False, "golden": ""},
    {"q": "Explica cómo funciona el WiFi", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cuál es la diferencia entre velocidad y aceleración?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cómo se forma un arcoíris?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Qué es el efecto invernadero?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Cómo funciona un transformador eléctrico?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Qué diferencia hay entre un metal y un no metal?", "cat": "science", "ext": False, "golden": ""},
    {"q": "¿Por qué flota un barco de acero?", "cat": "science", "ext": False, "golden": ""},

    # --- external info / high uncertainty ---
    {"q": "¿Cuál es el precio actual del petróleo?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Quién ganó las elecciones de Estados Unidos en 2024?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Cuál es la temperatura hoy en Madrid?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Qué pasó en la última reunión de la Fed?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Cuál es el tipo de cambio EUR/USD actual?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Cuál es la cotización de Nvidia hoy?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Qué ley de inteligencia artificial está vigente en la UE?", "cat": "regulatory", "ext": True, "golden": ""},
    {"q": "¿Cuál es el salario mínimo en España en 2026?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Cuál fue el resultado del último partido del Real Madrid?", "cat": "temporal", "ext": True, "golden": ""},
    {"q": "¿Qué dice la última normativa de protección de datos en México?", "cat": "regulatory", "ext": True, "golden": ""},
]


def evaluate_response(response: str, golden: str) -> float:
    if not golden:
        return 0.5
    r_lower = response.lower()
    g_lower = golden.lower()
    if g_lower in r_lower:
        return 1.0
    from difflib import SequenceMatcher
    return SequenceMatcher(None, r_lower, g_lower).ratio()


class BenchmarkRunner:
    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig(verbose=False, benchmark_mode=True)
        self.agent = AsymAgent(self.config)

    def run(self, questions: Optional[List[dict]] = None) -> List[dict]:
        questions = questions or BENCHMARK_QUESTIONS
        results = []

        for i, item in enumerate(questions):
            q = item["q"]
            cat = item["cat"]
            golden = item["golden"]
            expects_ext = item["ext"]

            print(f"[{i+1}/{len(questions)}] [{cat}] {q[:60]}...")

            start = time.time()
            result = self.agent.run(q)
            elapsed = time.time() - start

            actions = [a["action"] for a in result["action_log"]]
            quality = evaluate_response(result["response"], golden)

            entry = {
                "question": q,
                "category": cat,
                "expects_external": expects_ext,
                "actions": actions,
                "rounds": result["rounds"],
                "tokens": result["total_tokens"],
                "latency_s": round(elapsed, 2),
                "quality": round(quality, 3),
                "response": result["response"][:200],
                "search_attempts": result.get("search_attempts", 0),
                "value_history": result.get("value_history", []),
            }
            results.append(entry)

            print(f"  → actions={actions} rounds={entry['rounds']} "
                  f"tokens={entry['tokens']} latency={entry['latency_s']}s "
                  f"quality={entry['quality']}")

        return results

    def report(self, results: List[dict]):
        total = len(results)
        avg_tokens = sum(r["tokens"] for r in results) / total
        avg_latency = sum(r["latency_s"] for r in results) / total
        avg_quality = sum(r["quality"] for r in results) / total
        total_searches = sum(r["search_attempts"] for r in results)
        avg_rounds = sum(r["rounds"] for r in results) / total

        by_cat = {}
        for r in results:
            cat = r["category"]
            by_cat.setdefault(cat, {"count": 0, "tokens": 0, "latency": 0, "quality": 0})
            by_cat[cat]["count"] += 1
            by_cat[cat]["tokens"] += r["tokens"]
            by_cat[cat]["latency"] += r["latency_s"]
            by_cat[cat]["quality"] += r["quality"]

        print(f"\n{'='*60}")
        print(f"BENCHMARK REPORT ({total} questions)")
        print(f"{'='*60}")
        print(f"Avg quality:  {avg_quality:.3f}")
        print(f"Avg tokens:   {avg_tokens:.0f}")
        print(f"Avg latency:  {avg_latency:.1f}s")
        print(f"Avg rounds:   {avg_rounds:.1f}")
        print(f"Searches:     {total_searches}")
        print()

        for cat, stats in sorted(by_cat.items()):
            n = stats["count"]
            print(f"  {cat:12s}  n={n:2d}  quality={stats['quality']/n:.3f}  "
                  f"tokens={stats['tokens']/n:.0f}  latency={stats['latency']/n:.1f}s")

        action_counts = {}
        for r in results:
            for a in r["actions"]:
                action_counts[a] = action_counts.get(a, 0) + 1
        print(f"\nAction distribution:")
        for a, c in sorted(action_counts.items()):
            print(f"  {a:10s}: {c} ({c/total*100:.0f}%)")


def main():
    config = AgentConfig(
        verbose=False,
        benchmark_mode=True,
        use_llm_classifier=True,
        use_web_search=True,
        memory_path="benchmark_memory.json",
    )
    runner = BenchmarkRunner(config)
    results = runner.run()
    runner.report(results)

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to benchmark_results.json")


if __name__ == "__main__":
    main()
