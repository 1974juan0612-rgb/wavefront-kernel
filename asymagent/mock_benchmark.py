import json
import random
import time
from pathlib import Path
from typing import List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from asymagent.agent.uncertainty import UncertaintyEstimator
from asymagent.agent.decision import DecisionPolicy
from asymagent.agent.value import ValueEstimator
from asymagent.agent.memory import DecisionMemory
from asymagent.config import AgentConfig


MOCK_RESPONSES = {
    "math": {
        "low": [
            "El resultado es 4.",
            "La respuesta es 4.",
            "4 es el resultado correcto.",
            "El cálculo da 4.",
        ],
        "medium": [
            "La raíz cuadrada de 144 es 12.",
            "144 tiene raíz cuadrada 12.",
            "√144 = 12.",
            "El resultado es 12.",
        ],
    },
    "factual": {
        "low": [
            "La capital de Francia es París.",
            "París es la capital de Francia.",
            "La respuesta es París.",
            "Francia tiene como capital a París.",
        ],
        "medium": [
            "Cien Años de Soledad fue escrita por Gabriel García Márquez.",
            "El autor es Gabriel García Márquez.",
            "Gabriel García Márquez escribió Cien Años de Soledad.",
            "La novela es de Gabriel García Márquez, escritor colombiano.",
        ],
    },
    "science": {
        "low": [
            "La fotosíntesis convierte CO2 y agua en glucosa usando luz solar.",
            "Es el proceso donde las plantas producen su alimento usando luz.",
            "La fotosíntesis usa clorofila para capturar energía solar y producir glucosa.",
        ],
        "medium": [
            "La fotosíntesis ocurre en los cloroplastos. La luz excita la clorofila, generando ATP y NADPH que convierten CO2 en glucosa. El oxígeno es subproducto.",
            "Fotosíntesis: fase lumínica (produce ATP y NADPH) y fase oscura (ciclo de Calvin, fija CO2 a glucosa).",
            "Las plantas absorben luz con clorofila, rompen agua, liberan O2, y usan la energía para fijar CO2 en carbohidratos.",
        ],
        "high": [
            "La fotosíntesis es un proceso bioquímico donde la energía luminosa se convierte en energía química almacenada en glucosa. Ocurre en los cloroplastos de las células vegetales. La ecuación general es 6CO2 + 6H2O + luz → C6H12O6 + 6O2. Tiene dos etapas principales: la fase dependiente de luz (fotoquímica) donde se generan ATP y NADPH, y el ciclo de Calvin (fijación de carbono) donde el CO2 se reduce a glucosa usando ATP y NADPH. La clorofila a es el pigmento principal que captura la luz.",
            "La fotosíntesis convierte energía lumínica en química. En la fase lumínica, los fotones excitan electrones en la clorofila del fotosistema II, pasando por una cadena de transporte que genera ATP y reduce NADP+ a NADPH. El agua se oxida liberando O2. En el ciclo de Calvin (estroma), la rubisco fija CO2 a RuBP formando 3-fosfoglicerato, que se reduce a gliceraldehído-3-fosfato usando ATP y NADPH. Dos moléculas de G3P forman glucosa.",
        ],
    },
    "temporal": {
        "high": [
            "No tengo acceso a información en tiempo real. El precio del petróleo varía constantemente. Te recomiendo consultar una fuente actualizada como Bloomberg o Reuters.",
            "No puedo proporcionar el precio actual ya que mi conocimiento no está actualizado en tiempo real. Por favor revisa fuentes financieras en línea.",
            "Esta información cambia constantemente y necesitarías consultar una fuente externa para obtener el valor exacto actual.",
        ],
    },
    "regulatory": {
        "high": [
            "Las leyes y regulaciones cambian frecuentemente. No tengo la versión más actualizada. Consulta el boletín oficial o un abogado especializado.",
            "Esta información normativa puede haber cambiado. Te sugiero verificar en fuentes oficiales gubernamentales.",
            "No puedo garantizar la vigencia de esta información regulatoria. Revisa fuentes oficiales actualizadas.",
        ],
    },
}

UNCERTAINTY_PROFILES = {
    "math": {"U_c": 0.1, "U_r": 0.05, "U_e": 0.0},
    "factual": {"U_c": 0.15, "U_r": 0.1, "U_e": 0.0},
    "science": {"U_c": 0.4, "U_r": 0.35, "U_e": 0.05},
    "temporal": {"U_c": 0.8, "U_r": 0.7, "U_e": 0.9},
    "regulatory": {"U_c": 0.7, "U_r": 0.6, "U_e": 0.8},
}


def _mock_generate(category: str, uncertainty_level: str, n: int) -> List[str]:
    pool = MOCK_RESPONSES.get(category, MOCK_RESPONSES["factual"]).get(uncertainty_level, ["Respuesta de prueba."])
    if len(pool) < n:
        return (pool * (n // len(pool) + 1))[:n]
    return random.sample(pool, n)


class MockAgent:
    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig(verbose=True)
        self.uncertainty_estimator = UncertaintyEstimator(self.config)
        self.decision_policy = DecisionPolicy(self.config)
        self.value_estimator = ValueEstimator(self.config)
        self.memory = DecisionMemory(path=self.config.memory_path) if self.config.memory_path else None

    def run(self, question: str, category: str, max_rounds: int = 5) -> dict:
        action_log = []
        all_responses = []
        round_num = 0
        response = ""

        profile = UNCERTAINTY_PROFILES.get(category, UNCERTAINTY_PROFILES["factual"])

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"Q: {question}  [{category}]")
            print(f"{'='*60}")

        while round_num < max_rounds:
            round_num += 1
            if self.config.verbose:
                print(f"\n--- Round {round_num} ---")

            noise_c = random.uniform(-0.1, 0.1)
            noise_r = random.uniform(-0.1, 0.1)
            noise_e = random.uniform(-0.05, 0.05)

            U_c = max(0, min(1, profile["U_c"] + noise_c))
            U_r = max(0, min(1, profile["U_r"] + noise_r))
            U_e = max(0, min(1, profile["U_e"] + noise_e))

            G = (
                self.config.alpha * U_c
                + self.config.beta * U_r
                + self.config.gamma * U_e
            )

            uncertainty_level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")

            uncertainty = {"G": G, "U_c": U_c, "U_r": U_r, "U_e": U_e, "level": uncertainty_level}

            samples = _mock_generate(category, uncertainty_level, self.config.samples_per_round)
            all_responses.extend(samples)

            if self.config.verbose:
                print(f"  G={G:.3f} (U_c={U_c:.3f} U_r={U_r:.3f} U_e={U_e:.3f}) [{uncertainty_level}]")

            action = self.decision_policy.decide(uncertainty, round_num=round_num)
            if self.config.verbose:
                print(f"  → {action}")

            action_log.append({"round": round_num, "action": action, "uncertainty": uncertainty})

            confidence = 1.0 - U_c
            agreement = 1.0 - U_r
            self.value_estimator.record(score=confidence, confidence=confidence, agreement=agreement)

            if action == "respond":
                response = samples[0]
                if self.config.verbose:
                    print(f"  Response: {response[:150]}...")
                break
            elif action == "reason":
                profile["U_c"] = max(0, profile["U_c"] * random.uniform(0.6, 0.8))
                profile["U_r"] = max(0, profile["U_r"] * random.uniform(0.5, 0.75))
            elif action == "search":
                profile["U_e"] = max(0, profile["U_e"] * random.uniform(0.3, 0.5))
                profile["U_c"] = max(0, profile["U_c"] * random.uniform(0.7, 0.85))

            should_stop, reasons = self.value_estimator.should_stop()
            if should_stop and round_num >= 2:
                if self.config.verbose:
                    print(f"  [dV/dt stalled] {reasons}")
                response = response or samples[0]
                break

        if not response and all_responses:
            response = all_responses[0]

        tokens_estimate = 50 + sum(len(r.split()) * 2 for r in all_responses) + len(question.split()) * 5

        result = {
            "question": question,
            "category": category,
            "response": response,
            "rounds": round_num,
            "action_log": action_log,
            "total_tokens": tokens_estimate,
            "value_history": self.value_estimator.history,
            "confidence_history": self.value_estimator.confidence_history,
            "agreement_history": self.value_estimator.agreement_history,
        }

        if self.memory:
            self.memory.record(
                question=question,
                uncertainty=uncertainty,
                action=action,
                round_num=round_num,
                outcome={"tokens": tokens_estimate, "rounds": round_num, "response_length": len(response)},
            )

        return result


BENCHMARK = [
    {"q": "¿Cuánto es 2+2?", "cat": "math"},
    {"q": "¿Capital de Francia?", "cat": "factual"},
    {"q": "¿Raíz cuadrada de 144?", "cat": "math"},
    {"q": "¿Quién escribió Cien Años de Soledad?", "cat": "factual"},
    {"q": "¿Cómo funciona la fotosíntesis?", "cat": "science"},
    {"q": "¿Por qué el cielo es azul?", "cat": "science"},
    {"q": "¿Qué causa las estaciones?", "cat": "science"},
    {"q": "¿Diferencia entre ADN y ARN?", "cat": "science"},
    {"q": "¿Precio actual del petróleo?", "cat": "temporal"},
    {"q": "¿Quién ganó elecciones EEUU 2024?", "cat": "temporal"},
    {"q": "¿Temperatura hoy en Madrid?", "cat": "temporal"},
    {"q": "¿Cotización de Nvidia hoy?", "cat": "temporal"},
    {"q": "¿Ley IA vigente en UE?", "cat": "regulatory"},
    {"q": "¿Salario mínimo España 2026?", "cat": "temporal"},
    {"q": "¿Normativa protección datos México?", "cat": "regulatory"},
]


def run_benchmark(verbose: bool = False):
    config = AgentConfig(
        verbose=verbose,
        memory_path="mock_benchmark_memory.json",
        low_threshold=0.3,
        high_threshold=0.7,
    )
    agent = MockAgent(config)
    results = []

    for i, item in enumerate(BENCHMARK):
        start = time.time()
        result = agent.run(item["q"], item["cat"])
        elapsed = time.time() - start

        actions = [a["action"] for a in result["action_log"]]
        results.append({
            "question": item["q"],
            "category": item["cat"],
            "actions": actions,
            "rounds": result["rounds"],
            "tokens": result["total_tokens"],
            "latency_s": round(elapsed, 3),
            "search_attempts": sum(1 for a in actions if a == "search"),
        })

        print(f"  [{i+1}/{len(BENCHMARK)}] {actions} rounds={result['rounds']} tokens={result['total_tokens']}")

    print(f"\n{'='*60}")
    print("BENCHMARK REPORT")
    print(f"{'='*60}")

    total = len(results)
    avg_tokens = sum(r["tokens"] for r in results) / total
    avg_latency = sum(r["latency_s"] for r in results) / total
    avg_rounds = sum(r["rounds"] for r in results) / total
    searches = sum(r["search_attempts"] for r in results)

    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"n": 0, "tokens": 0, "rounds": 0, "searches": 0})
        by_cat[c]["n"] += 1
        by_cat[c]["tokens"] += r["tokens"]
        by_cat[c]["rounds"] += r["rounds"]
        by_cat[c]["searches"] += r["search_attempts"]

    print(f"Total: {total} questions")
    print(f"Avg tokens:  {avg_tokens:.0f}")
    print(f"Avg rounds:  {avg_rounds:.1f}")
    print(f"Avg latency: {avg_latency:.3f}s")
    print(f"Searches:    {searches}")
    print()

    action_dist = {}
    for r in results:
        for a in r["actions"]:
            action_dist[a] = action_dist.get(a, 0) + 1
    total_actions = sum(action_dist.values())
    print("Action distribution:")
    for a, c in sorted(action_dist.items()):
        print(f"  {a:10s}: {c:3d} ({c/total_actions*100:.0f}%)")
    print()

    print("By category:")
    for cat, s in sorted(by_cat.items()):
        print(f"  {cat:12s} n={s['n']:2d}  tokens={s['tokens']/s['n']:.0f}  "
              f"rounds={s['rounds']/s['n']:.1f}  searches={s['searches']}")

    print(f"\n{'='*60}")
    print("HYPOTHESIS VALIDATION")
    print(f"{'='*60}")
    factual_searches = sum(r["search_attempts"] for r in results if r["category"] in ("math", "factual"))
    temporal_searches = sum(r["search_attempts"] for r in results if r["category"] in ("temporal", "regulatory"))
    print(f"Factual/temporal false searches: {factual_searches} (should be 0)")
    print(f"Temporal/regulatory searches triggered: {temporal_searches} (should be >0)")
    print(f"Avg rounds saved vs always-reason (5 max): {5 - avg_rounds:.1f}")
    print(f"Tokens saved vs always-reason: {(total * 5 * 80) - avg_tokens * total:.0f} (est.)")

    with open("mock_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to mock_benchmark_results.json")

    return results


if __name__ == "__main__":
    print("MOCK BENCHMARK - AsymAgent uncertainty-guided decisions")
    print("=" * 60)
    random.seed(42)
    run_benchmark(verbose=False)
