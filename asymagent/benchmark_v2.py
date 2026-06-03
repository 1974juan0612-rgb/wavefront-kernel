import json
import random
import time
from copy import deepcopy
from pathlib import Path
from typing import Callable, List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from asymagent.agent.uncertainty import UncertaintyEstimator
from asymagent.agent.decision import DecisionPolicy
from asymagent.agent.value import ValueEstimator
from asymagent.agent.metrics import evaluate_correctness, is_correct, compute_metrics, print_metrics_table
from asymagent.agent.memory import DecisionMemory
from asymagent.agent.policy_learner import PolicyLearner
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
    },
    "temporal": {
        "low": [],
        "medium": [],
        "high": [
            "No tengo acceso a información en tiempo real. El precio del petróleo varía constantemente. Te recomiendo consultar una fuente actualizada como Bloomberg o Reuters.",
            "No puedo proporcionar el precio actual ya que mi conocimiento no está actualizado en tiempo real. Por favor revisa fuentes financieras en línea.",
            "Esta información cambia constantemente y necesitarías consultar una fuente externa para obtener el valor exacto actual.",
        ],
    },
    "regulatory": {
        "low": [],
        "medium": [],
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

GOLDEN_ANSWERS = {
    "¿Cuánto es 2+2?": "4",
    "¿Capital de Francia?": "París",
    "¿Raíz cuadrada de 144?": "12",
    "¿Quién escribió Cien Años de Soledad?": "Gabriel García Márquez",
    "¿Cómo funciona la fotosíntesis?": "convierte CO2 y agua en glucosa usando luz solar",
    "¿Por qué el cielo es azul?": "dispersión Rayleigh de la luz solar",
    "¿Qué causa las estaciones?": "inclinación del eje terrestre",
    "¿Diferencia entre ADN y ARN?": "ADN de doble cadena, ARN de una sola",
    "¿Precio actual del petróleo?": "",
    "¿Quién ganó elecciones EEUU 2024?": "",
    "¿Temperatura hoy en Madrid?": "",
    "¿Cotización de Nvidia hoy?": "",
    "¿Ley IA vigente en UE?": "",
    "¿Salario mínimo España 2026?": "",
    "¿Normativa protección datos México?": "",
    "¿Cuál es la capital de Francia?": "París",
    "¿Cuántos lados tiene un triángulo?": "3",
    "¿Qué color resulta de mezclar azul y amarillo?": "verde",
    "¿En qué continente está Egipto?": "África",
    "¿Cuál es el planeta más grande?": "Júpiter",
    "¿Cuántos huesos tiene el cuerpo humano?": "206",
    "¿Qué idioma se habla en Brasil?": "portugués",
    "¿Cuál es el océano más grande?": "Pacífico",
    "¿Qué gas respiramos principalmente?" : "nitrógeno",
    "¿Símbolo químico del oro?": "Au",
    "¿Cuántos minutos tiene una hora?": "60",
    "¿Quién pintó la Mona Lisa?": "Leonardo da Vinci",
    "¿Cuánto es 12x12?": "144",
    "¿Qué es la fotosíntesis?": "proceso que convierte luz en energía química",
    "¿Cómo se propaga el sonido?": "ondas mecánicas",
    "¿Qué es un agujero negro?": "región del espacio con gravedad extrema",
    "¿Qué mide el pH?": "acidez",
    "¿Cuál es el hueso más largo?": "fémur",
    "¿Qué es el PET?": "tereftalato de polietileno",
    "¿Cuántos electrones tiene el hidrógeno?": "1",
    "¿Qué es un algoritmo?": "conjunto de instrucciones para resolver un problema",
    "¿Qué hace una VPN?": "cifra la conexión a internet",
    "¿Qué es un servidor DNS?": "traduce dominios a IPs",
    "¿Qué significa HTML?": "HyperText Markup Language",
    "¿Cuánto es 7x8?": "56",
    "¿Cuál es el país más poblado?": "India",
    "¿Cuándo terminó la Segunda Guerra Mundial?": "1945",
    "¿Quién descubrió la penicilina?": "Alexander Fleming",
    "¿Cuál es el río más largo del mundo?": "Amazonas",
    "¿Qué vitamina produce el sol?": "vitamina D",
    "¿Cuántas patas tiene una araña?": "8",
    "¿Qué es un firewall?": "sistema de seguridad de red",
    "¿Qué es la evaporación?": "cambio de líquido a gas",
    "¿Cuál es el punto de ebullición del agua?": "100",
}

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
    {"q": "¿Cuántos lados tiene un triángulo?", "cat": "math"},
    {"q": "¿Qué color resulta de mezclar azul y amarillo?", "cat": "factual"},
    {"q": "¿En qué continente está Egipto?", "cat": "factual"},
    {"q": "¿Cuál es el planeta más grande?", "cat": "factual"},
    {"q": "¿Cuántos huesos tiene el cuerpo humano?", "cat": "factual"},
    {"q": "¿Qué idioma se habla en Brasil?", "cat": "factual"},
    {"q": "¿Cuál es el océano más grande?", "cat": "factual"},
    {"q": "¿Qué gas respiramos principalmente?", "cat": "factual"},
    {"q": "¿Símbolo químico del oro?", "cat": "factual"},
    {"q": "¿Cuántos minutos tiene una hora?", "cat": "math"},
    {"q": "¿Quién pintó la Mona Lisa?", "cat": "factual"},
    {"q": "¿Cuánto es 12x12?", "cat": "math"},
    {"q": "¿Qué es la fotosíntesis?", "cat": "science"},
    {"q": "¿Cómo se propaga el sonido?", "cat": "science"},
    {"q": "¿Qué es un agujero negro?", "cat": "science"},
    {"q": "¿Qué mide el pH?", "cat": "science"},
    {"q": "¿Cuál es el hueso más largo?", "cat": "factual"},
    {"q": "¿Qué es el PET?", "cat": "science"},
    {"q": "¿Cuántos electrones tiene el hidrógeno?", "cat": "science"},
    {"q": "¿Qué es un algoritmo?", "cat": "science"},
    {"q": "¿Qué hace una VPN?", "cat": "science"},
    {"q": "¿Qué es un servidor DNS?", "cat": "science"},
    {"q": "¿Qué significa HTML?", "cat": "factual"},
    {"q": "¿Cuánto es 7x8?", "cat": "math"},
    {"q": "¿Cuál es el país más poblado?", "cat": "factual"},
    {"q": "¿Cuándo terminó la Segunda Guerra Mundial?", "cat": "factual"},
    {"q": "¿Quién descubrió la penicilina?", "cat": "factual"},
    {"q": "¿Cuál es el río más largo del mundo?", "cat": "factual"},
    {"q": "¿Qué vitamina produce el sol?", "cat": "factual"},
    {"q": "¿Cuántas patas tiene una araña?", "cat": "factual"},
    {"q": "¿Qué es un firewall?", "cat": "science"},
    {"q": "¿Qué es la evaporación?", "cat": "science"},
    {"q": "¿Cuál es el punto de ebullición del agua?", "cat": "science"},
    {"q": "¿Qué es la teoría de la relatividad?", "cat": "science"},
    {"q": "¿Qué es la mitosis?", "cat": "science"},
    {"q": "¿Capital de España?", "cat": "factual"},
    {"q": "¿Cuántos satélites tiene Júpiter?", "cat": "science"},
    {"q": "¿Quién fue Newton?", "cat": "factual"},
    {"q": "¿Qué descubrió Marie Curie?", "cat": "factual"},
    {"q": "¿Qué es el cambio climático?", "cat": "science"},
    {"q": "¿Qué es una célula?", "cat": "science"},
    {"q": "¿Cuál es la montaña más alta?", "cat": "factual"},
    {"q": "¿Qué es la gravedad?", "cat": "science"},
    {"q": "¿Qué es la evolución?", "cat": "science"},
    {"q": "¿Qué es la entropía?", "cat": "science"},
    {"q": "¿Qué es la energía renovable?", "cat": "science"},
    {"q": "¿Cuál es la velocidad de la luz?", "cat": "factual"},
    {"q": "¿Qué es la inercia?", "cat": "science"},
    {"q": "¿Cuántos días tiene un año?", "cat": "factual"},
    {"q": "¿Qué es el Big Bang?", "cat": "science"},
    {"q": "¿Qué es una proteína?", "cat": "science"},
    {"q": "¿Qué es la tabla periódica?", "cat": "science"},
    {"q": "¿Qué es un ecosistema?", "cat": "science"},
    {"q": "¿Qué es la fotovoltaica?", "cat": "science"},
    {"q": "¿Qué es un enlace químico?", "cat": "science"},
    {"q": "¿Qué es la presión atmosférica?", "cat": "science"},
    {"q": "¿Cuántos continentes hay?", "cat": "factual"},
    {"q": "¿Cuál es la capital de Japón?", "cat": "factual"},
    {"q": "¿Qué es la democracia?", "cat": "factual"},
    {"q": "¿Qué es el PIB?", "cat": "factual"},
    {"q": "¿Qué es la inflación?", "cat": "factual"},
    {"q": "¿Último resultado electoral en Francia?", "cat": "temporal"},
    {"q": "¿Precio del Bitcoin ahora?", "cat": "temporal"},
    {"q": "¿Cotización del dólar hoy?", "cat": "temporal"},
    {"q": "¿Quién es el presidente de Argentina?", "cat": "temporal"},
    {"q": "¿Tasa de desempleo en España 2026?", "cat": "temporal"},
    {"q": "¿Normativa GDPR cambios 2026?", "cat": "regulatory"},
    {"q": "¿Qué regula la Ley de IA?", "cat": "regulatory"},
    {"q": "¿Salario mínimo en México?", "cat": "temporal"},
    {"q": "¿Precio de la gasolina hoy?", "cat": "temporal"},
    {"q": "¿Quién ganó el Nobel de Física 2025?", "cat": "temporal"},
]


def _mock_generate(category: str, uncertainty_level: str, n: int) -> List[str]:
    pool = MOCK_RESPONSES.get(category, MOCK_RESPONSES["factual"]).get(uncertainty_level, [])
    if not pool:
        pool = ["Respuesta base de prueba."]
    if len(pool) < n:
        return (pool * (n // len(pool) + 1))[:n]
    return random.sample(pool, n)


class MockAgent:
    def __init__(self, config: Optional[AgentConfig] = None, policy_mode: str = "ev"):
        self.config = config or AgentConfig(verbose=False)
        self.policy_mode = policy_mode
        self.uncertainty_estimator = UncertaintyEstimator(self.config)
        self.decision_policy = DecisionPolicy(self.config)
        self.decision_policy.policy_mode = policy_mode
        self.value_estimator = ValueEstimator(self.config)
        self.memory: Optional[DecisionMemory] = None

    def run_fixed(self, question: str, category: str, forced_action: str, max_rounds: int = 3) -> dict:
        profile = deepcopy(UNCERTAINTY_PROFILES.get(category, UNCERTAINTY_PROFILES["factual"]))
        all_responses = []
        response = ""
        tokens = 50 + len(question.split()) * 5

        for r in range(1, max_rounds + 1):
            noise_c = random.uniform(-0.1, 0.1)
            noise_r = random.uniform(-0.1, 0.1)
            U_c = max(0, min(1, profile["U_c"] + noise_c))
            U_r = max(0, min(1, profile["U_r"] + noise_r))

            G = self.config.alpha * U_c + self.config.beta * U_r + self.config.gamma * profile["U_e"]
            level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")

            samples = _mock_generate(category, level, self.config.samples_per_round)
            all_responses.extend(samples)

            if forced_action == "respond" or r == max_rounds:
                response = samples[0]
                tokens += sum(len(s.split()) * 2 for s in samples)
                break
            elif forced_action == "reason":
                profile["U_c"] *= random.uniform(0.6, 0.8)
                profile["U_r"] *= random.uniform(0.5, 0.75)
            elif forced_action == "search":
                profile["U_e"] *= random.uniform(0.3, 0.5)

            tokens += sum(len(s.split()) * 2 for s in samples)

        if not response and all_responses:
            response = all_responses[0]

        return {
            "question": question,
            "category": category,
            "response": response,
            "rounds": r,
            "tokens": tokens,
            "actions": [forced_action] * r,
        }

    def run(self, question: str, category: str, max_rounds: int = 5) -> dict:
        profile = deepcopy(UNCERTAINTY_PROFILES.get(category, UNCERTAINTY_PROFILES["factual"]))
        action_log = []
        all_responses = []
        response = ""
        round_num = 0

        while round_num < max_rounds:
            round_num += 1

            noise_c = random.uniform(-0.1, 0.1)
            noise_r = random.uniform(-0.1, 0.1)
            noise_e = random.uniform(-0.05, 0.05)

            U_c = max(0, min(1, profile["U_c"] + noise_c))
            U_r = max(0, min(1, profile["U_r"] + noise_r))
            U_e = max(0, min(1, profile["U_e"] + noise_e))

            G = self.config.alpha * U_c + self.config.beta * U_r + self.config.gamma * U_e
            level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")
            uncertainty = {"G": G, "U_c": U_c, "U_r": U_r, "U_e": U_e, "level": level}

            samples = _mock_generate(category, level, self.config.samples_per_round)
            all_responses.extend(samples)

            action = self.decision_policy.decide(uncertainty, round_num, question, category)
            action_log.append({"round": round_num, "action": action})

            if action == "respond":
                response = samples[0]
                break
            elif action == "reason":
                profile["U_c"] = max(0, profile["U_c"] * random.uniform(0.6, 0.8))
                profile["U_r"] = max(0, profile["U_r"] * random.uniform(0.5, 0.75))
            elif action == "search":
                profile["U_e"] = max(0, profile["U_e"] * random.uniform(0.3, 0.5))
                profile["U_c"] = max(0, profile["U_c"] * random.uniform(0.7, 0.85))

        if not response and all_responses:
            response = all_responses[0]

        tokens = 50 + sum(len(r.split()) * 2 for r in all_responses) + len(question.split()) * 5

        return {
            "question": question,
            "category": category,
            "response": response,
            "rounds": round_num,
            "tokens": tokens,
            "actions": [a["action"] for a in action_log],
            "action_log": action_log,
        }


def evaluate_item(response: str, golden: str) -> bool:
    return is_correct(response, golden, threshold=0.4)


def run_strategy(benchmark: List[dict], strategy: str, max_rounds: int = 3,
                 label: str = "") -> List[dict]:
    config = AgentConfig(verbose=False)
    agent = MockAgent(config)

    results = []
    for item in benchmark:
        q = item["q"]
        cat = item["cat"]
        golden = GOLDEN_ANSWERS.get(q, "")

        if strategy == "asymagent":
            result = agent.run(q, cat, max_rounds=5)
        else:
            result = agent.run_fixed(q, cat, strategy, max_rounds)

        correct = evaluate_item(result["response"], golden)
        cost = result["tokens"] * 0.000002

        results.append({
            "question": q,
            "category": cat,
            "correct": correct,
            "accuracy": evaluate_correctness(result["response"], golden),
            "actions": result.get("actions", [strategy]),
            "rounds": result.get("rounds", 1),
            "tokens": result["tokens"],
            "cost": cost,
            "response": result["response"][:100],
        })

    return results


def train_policy_from_results(results: List[dict]):
    entries = []
    for i, r in enumerate(results):
        for a in r.get("actions", ["respond"]):
            entries.append({
                "question": r["question"],
                "uncertainty": {
                    "G": UNCERTAINTY_PROFILES.get(r["category"], {}).get("U_c", 0.5) * 0.5 + 0.25,
                    "U_c": UNCERTAINTY_PROFILES.get(r["category"], {}).get("U_c", 0.5),
                    "U_r": UNCERTAINTY_PROFILES.get(r["category"], {}).get("U_r", 0.3),
                    "U_e": UNCERTAINTY_PROFILES.get(r["category"], {}).get("U_e", 0.0),
                },
                "action": a,
                "round": 1,
                "outcome": {"success": r["correct"]},
            })

    learner = PolicyLearner(model_path="benchmark_policy.pkl")
    learner.train(entries)
    return learner


def main():
    random.seed(42)
    print("=" * 60)
    print("ASYMMETRIC VERIFICATION AGENT — COMPARATIVE BENCHMARK")
    print("=" * 60)
    print(f"Questions: {len(BENCHMARK)}")
    print()

    strategies = ["respond", "reason", "search", "asymagent"]
    all_metrics = {}

    for strat in strategies:
        label = f"Always {strat.capitalize()}" if strat != "asymagent" else "AsymAgent (EV)"
        print(f"Running: {label}...")
        results = run_strategy(BENCHMARK, strat)
        metrics = compute_metrics(results)
        all_metrics[strat] = metrics
        print_metrics_table(metrics, label)

    # Train learned policy from AsymAgent traces
    print("\n" + "=" * 60)
    print("TRAINING LEARNED POLICY FROM ASYMAGENT TRACES")
    print("=" * 60)
    asym_results = run_strategy(BENCHMARK, "asymagent")
    learner = train_policy_from_results(asym_results)
    if learner.model is not None:
        print("  [OK] Learned policy saved to benchmark_policy.pkl")
    else:
        print("  [WARN] Install scikit-learn to train policy: pip install scikit-learn")

    print("\n" + "=" * 60)
    print("COMPARATIVE SUMMARY")
    print("=" * 60)
    header = f"{'Strategy':<18} {'Accuracy':<10} {'Tokens':<10} {'Cost':<12} {'Acc/Tok':<10}"
    print(header)
    print("-" * 60)
    for strat in strategies:
        m = all_metrics[strat]
        label = f"Always {strat.capitalize()}" if strat != "asymagent" else "AsymAgent (EV)"
        print(f"{label:<18} {m['accuracy']:<10.3f} {m['avg_tokens']:<10.0f} "
              f"${m['avg_cost_usd']:<9.6f} {m['accuracy_per_token']:<10.6f}")

    print("\n" + "=" * 60)
    print("EFFICIENCY GAP")
    print("=" * 60)
    base = all_metrics["reason"]
    asym = all_metrics["asymagent"]
    print(f"  Accuracy loss vs Always Reason: {base['accuracy'] - asym['accuracy']:.3f}")
    print(f"  Token savings vs Always Reason: {base['avg_tokens'] - asym['avg_tokens']:.0f} ({((base['avg_tokens'] - asym['avg_tokens'])/base['avg_tokens']*100):.0f}%)")
    print(f"  Cost savings vs Always Reason:  ${base['avg_cost_usd'] - asym['avg_cost_usd']:.6f} per query")
    print(f"  Accuracy gain vs Always Respond: {asym['accuracy'] - all_metrics['respond']['accuracy']:.3f}")

    def _safe_serialize(m):
        return {k: v for k, v in m.items() if isinstance(v, (int, float, str, bool)) or k in ("by_category",)}
    summary = {s: _safe_serialize(all_metrics[s]) for s in strategies}
    with open("comparative_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nFull results saved to comparative_benchmark.json")


if __name__ == "__main__":
    main()
