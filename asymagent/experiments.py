import json
import random
from copy import deepcopy
from pathlib import Path
from typing import List, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from asymagent.agent.metrics import evaluate_correctness, is_correct, compute_metrics, print_metrics_table
from asymagent.config import AgentConfig


MOCK_RESPONSES = {
    "math": {
        "low": ["El resultado es 4.", "La respuesta es 4.", "4.", "El cálculo da 4."],
        "medium": ["La raíz cuadrada de 144 es 12.", "144 tiene raíz cuadrada 12.", "√144 = 12.", "El resultado es 12."],
    },
    "factual": {
        "low": ["La capital de Francia es París.", "París es la capital de Francia.", "La respuesta es París.", "Francia tiene como capital a París."],
        "medium": ["Cien Años de Soledad fue escrita por Gabriel García Márquez.", "El autor es Gabriel García Márquez.", "Gabriel García Márquez escribió Cien Años de Soledad.", "La novela es de Gabriel García Márquez, escritor colombiano."],
    },
    "science": {
        "low": ["La fotosíntesis convierte CO2 y agua en glucosa usando luz solar.", "Es el proceso donde las plantas producen su alimento usando luz."],
        "medium": ["La fotosíntesis ocurre en los cloroplastos. La luz excita la clorofila, generando ATP y NADPH que convierten CO2 en glucosa.", "Fotosíntesis: fase lumínica produce ATP y NADPH, fase oscura fija CO2 a glucosa."],
    },
    "temporal": {
        "low": [],
        "medium": [],
        "high": ["No tengo acceso a información en tiempo real. Te recomiendo consultar una fuente actualizada.", "No puedo proporcionar el dato actual ya que mi conocimiento no está actualizado en tiempo real."],
    },
    "regulatory": {
        "low": [], "medium": [],
        "high": ["Las leyes cambian frecuentemente. Consulta el boletín oficial.", "Esta información normativa puede haber cambiado. Verifica fuentes oficiales."],
    },
}

UNCERTAINTY_PROFILES = {
    "math":        {"U_c": 0.10, "U_r": 0.05, "U_e": 0.00},
    "factual":     {"U_c": 0.15, "U_r": 0.10, "U_e": 0.00},
    "science":     {"U_c": 0.40, "U_r": 0.35, "U_e": 0.05},
    "temporal":    {"U_c": 0.80, "U_r": 0.70, "U_e": 0.90},
    "regulatory":  {"U_c": 0.70, "U_r": 0.60, "U_e": 0.80},
}

GOLDEN = {
    "2+2": "4", "capital de Francia": "París", "raíz cuadrada de 144": "12",
    "Cien Años de Soledad": "García Márquez", "fotosíntesis": "glucosa",
    "cielo es azul": "Rayleigh", "estaciones": "eje terrestre",
    "ADN y ARN": "doble cadena", "precio del petróleo": "",
    "elecciones EEUU 2024": "", "temperatura hoy Madrid": "",
    "Nvidia": "", "Ley IA": "", "salario mínimo": "",
    "protección datos México": "", "triángulo": "3",
    "azul y amarillo": "verde", "Egipto": "África",
    "planeta más grande": "Júpiter", "huesos": "206",
    "Brasil": "portugués", "océano más grande": "Pacífico",
    "gas respiramos": "nitrógeno", "oro": "Au",
    "minutos hora": "60", "Mona Lisa": "Leonardo da Vinci",
    "12x12": "144", "sonido": "ondas", "agujero negro": "gravedad",
    "pH": "acidez", "hueso más largo": "fémur",
    "PET": "polietileno", "electrones hidrógeno": "1",
    "algoritmo": "instrucciones", "VPN": "cifra",
    "DNS": "dominos", "HTML": "HyperText",
    "7x8": "56", "país más poblado": "India",
    "Segunda Guerra Mundial": "1945", "penicilina": "Fleming",
    "río más largo": "Amazonas", "vitamina sol": "D",
    "patas araña": "8", "firewall": "seguridad",
    "evaporación": "gas", "ebullición agua": "100",
    "capital de España": "Madrid", "satélites Júpiter": "",
    "Newton": "física", "Marie Curie": "radio",
    "cambio climático": "", "célula": "", "montaña más alta": "Everest",
    "gravedad": "", "evolución": "", "entropía": "",
    "energía renovable": "", "velocidad de la luz": "299792",
    "inercia": "", "días año": "365", "Big Bang": "",
    "proteína": "", "tabla periódica": "", "ecosistema": "",
    "fotovoltaica": "", "enlace químico": "", "presión atmosférica": "",
    "continentes": "7", "capital de Japón": "Tokio",
    "democracia": "", "PIB": "", "inflación": "",
    "resultado electoral Francia": "", "Bitcoin": "",
    "dólar hoy": "", "presidente Argentina": "",
    "desempleo España": "", "GDPR": "", "Ley de IA": "",
    "salario mínimo México": "", "gasolina hoy": "",
    "Nobel de Física 2025": "",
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
    {"q": "¿Cómo se propaga el sonido?", "cat": "science"},
    {"q": "¿Qué es un agujero negro?", "cat": "science"},
    {"q": "¿Qué mide el pH?", "cat": "science"},
    {"q": "¿Cuál es el hueso más largo?", "cat": "factual"},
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
    {"q": "¿Capital de España?", "cat": "factual"},
    {"q": "¿Quién fue Newton?", "cat": "factual"},
    {"q": "¿Qué descubrió Marie Curie?", "cat": "factual"},
    {"q": "¿Cuál es la montaña más alta?", "cat": "factual"},
    {"q": "¿Cuál es la velocidad de la luz?", "cat": "factual"},
    {"q": "¿Cuántos días tiene un año?", "cat": "factual"},
    {"q": "¿Cuántos continentes hay?", "cat": "factual"},
    {"q": "¿Cuál es la capital de Japón?", "cat": "factual"},
    {"q": "¿Qué es la teoría de la relatividad?", "cat": "science"},
    {"q": "¿Qué es la mitosis?", "cat": "science"},
    {"q": "¿Cuántos satélites tiene Júpiter?", "cat": "science"},
    {"q": "¿Qué es el cambio climático?", "cat": "science"},
    {"q": "¿Qué es una célula?", "cat": "science"},
    {"q": "¿Qué es la gravedad?", "cat": "science"},
    {"q": "¿Qué es la evolución?", "cat": "science"},
    {"q": "¿Qué es la entropía?", "cat": "science"},
    {"q": "¿Qué es la energía renovable?", "cat": "science"},
    {"q": "¿Qué es la inercia?", "cat": "science"},
    {"q": "¿Qué es el Big Bang?", "cat": "science"},
    {"q": "¿Qué es una proteína?", "cat": "science"},
    {"q": "¿Qué es la tabla periódica?", "cat": "science"},
    {"q": "¿Qué es un ecosistema?", "cat": "science"},
    {"q": "¿Qué es la fotovoltaica?", "cat": "science"},
    {"q": "¿Qué es un enlace químico?", "cat": "science"},
    {"q": "¿Qué es la presión atmosférica?", "cat": "science"},
    {"q": "¿Qué es la democracia?", "cat": "factual"},
    {"q": "¿Qué es el PIB?", "cat": "factual"},
    {"q": "¿Qué es la inflación?", "cat": "factual"},
    {"q": "¿Qué es el PET?", "cat": "science"},
    {"q": "¿Cuántos electrones tiene el hidrógeno?", "cat": "science"},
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


def _find_golden(q: str) -> str:
    ql = q.lower().strip("¿?").strip()
    for key, val in GOLDEN.items():
        if key.lower() in ql:
            return val
    return ""


def _mock(profile: dict, samples_per_round: int, cat: str, level: str) -> List[str]:
    pool = MOCK_RESPONSES.get(cat, MOCK_RESPONSES["factual"]).get(level, ["Respuesta."])
    if not pool:
        pool = ["Dato no disponible sin consulta externa."]
    return random.sample(pool, min(len(pool), samples_per_round))


def _run_agent_config(ablation: str, verbose: bool = False) -> dict:
    """Run agent with given ablation. ablation in ('none','no_ue','no_ur','no_uc')"""
    alpha, beta, gamma = 0.4, 0.4, 0.2
    if ablation == "no_ue":
        gamma = 0.0
        alpha, beta = 0.5, 0.5
    elif ablation == "no_ur":
        beta = 0.0
        alpha, gamma = 0.6, 0.4
    elif ablation == "no_uc":
        alpha = 0.0
        beta, gamma = 0.6, 0.4

    results = []
    for item in BENCHMARK:
        q = item["q"]
        cat = item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"]))
        all_resps = []
        response = ""
        round_num = 0
        actions = []

        for r in range(1, 6):
            round_num = r
            noise = lambda: random.uniform(-0.1, 0.1)
            U_c = max(0, min(1, profile["U_c"] + noise()))
            U_r = max(0, min(1, profile["U_r"] + noise()))
            U_e = max(0, min(1, profile["U_e"] + noise() * 0.5))

            G = alpha * U_c + beta * U_r + gamma * U_e
            level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")

            samples = _mock(profile, 3, cat, level)
            all_resps.extend(samples)

            if level == "low":
                action = "respond"
            elif level == "high" and U_e > 0.5:
                action = "search"
            else:
                action = "reason"

            actions.append(action)

            if action == "respond":
                response = samples[0] if samples else ""
                break
            elif action == "reason":
                profile["U_c"] *= random.uniform(0.6, 0.8)
                profile["U_r"] *= random.uniform(0.5, 0.75)
            elif action == "search":
                profile["U_e"] *= random.uniform(0.3, 0.5)
                profile["U_c"] *= random.uniform(0.7, 0.85)

        if not response and all_resps:
            response = all_resps[0]

        tokens = 50 + sum(len(r.split()) * 2 for r in all_resps) + len(q.split()) * 5
        cost = tokens * 0.000002

        results.append({
            "question": q, "category": cat, "correct": is_correct(response, golden, 0.4),
            "accuracy_score": evaluate_correctness(response, golden),
            "actions": actions, "rounds": round_num, "tokens": tokens, "cost": cost,
        })

    return compute_metrics(results)


def run_ablations():
    print("=" * 60)
    print("EXPERIMENTO C: ABLATION STUDY")
    print("=" * 60)
    print("Eliminando componentes de G = alpha*U_c + beta*U_r + gamma*U_e")
    print()

    ablations = [
        ("none",   "Completo (Uc+Ur+Ue)"),
        ("no_ue",  "Sin U_e  (Uc+Ur)"),
        ("no_ur",  "Sin U_r  (Uc+Ue)"),
        ("no_uc",  "Sin U_c  (Ur+Ue)"),
    ]

    all_metrics = {}
    for key, label in ablations:
        metrics = _run_agent_config(key)
        all_metrics[key] = metrics
        print(f"\n  [{label}]")
        print(f"    Accuracy: {metrics['accuracy']:.3f}  Tokens: {metrics['avg_tokens']:.0f}  "
              f"Acc/Token: {metrics['accuracy_per_token']:.6f}  Cost/q: ${metrics['avg_cost_usd']:.6f}")

    print("\n" + "=" * 60)
    print("ABLATION SUMMARY")
    print(f"{'Ablation':<20} {'Accuracy':<10} {'Tokens':<10} {'Acc/Tok':<12} {'Cost/q':<12}")
    print("-" * 64)
    for key, label in ablations:
        m = all_metrics[key]
        print(f"{label:<20} {m['accuracy']:<10.3f} {m['avg_tokens']:<10.0f} "
              f"{m['accuracy_per_token']:<12.6f} ${m['avg_cost_usd']:<9.6f}")

    return all_metrics


def run_pareto():
    print("\n\n" + "=" * 60)
    print("EXPERIMENTO B: PARETO FRONTIER (Accuracy vs Cost)")
    print("=" * 60)

    strategies = [
        ("Always Respond", _run_agent_config.__wrapped__ if False else None),
    ]

    random.seed(42)
    variants = []

    # Always Respond
    cfg = AgentConfig(verbose=False)
    from copy import deepcopy
    results = []
    for item in BENCHMARK:
        q, cat = item["q"], item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"]))
        samples = _mock(profile, 3, cat, "low")
        tok = 50 + sum(len(s.split())*2 for s in samples) + len(q.split())*5
        results.append({"correct": is_correct(samples[0], golden, 0.4), "tokens": tok, "cost": tok*0.000002})
    variants.append(("Always Respond", results))

    # Always Reason (3 rounds)
    results = []
    for item in BENCHMARK:
        q, cat = item["q"], item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"]))
        all_s = []
        for r in range(3):
            level = "medium" if r < 2 else "low"
            samples = _mock(profile, 3, cat, level)
            all_s.extend(samples)
            profile["U_c"] *= 0.7
            profile["U_r"] *= 0.6
        tok = 50 + sum(len(s.split())*2 for s in all_s) + len(q.split())*5
        results.append({"correct": is_correct(all_s[0], golden, 0.4), "tokens": tok, "cost": tok*0.000002})
    variants.append(("Always Reason (3r)", results))

    # Always Search (2 rounds)
    results = []
    for item in BENCHMARK:
        q, cat = item["q"], item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"]))
        all_s = []
        for r in range(2):
            samples = _mock(profile, 3, cat, "high")
            all_s.extend(samples)
            profile["U_e"] *= 0.4
        tok = 50 + sum(len(s.split())*2 for s in all_s) + len(q.split())*5
        results.append({"correct": is_correct(all_s[0], golden, 0.4), "tokens": tok, "cost": tok*0.000002})
    variants.append(("Always Search (2r)", results))

    # AsymAgent (EV)
    results = []
    for item in BENCHMARK:
        q, cat = item["q"], item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"]))
        all_s = []
        action_seq = []
        for r in range(5):
            U_c = max(0, min(1, profile["U_c"] + random.uniform(-0.1,0.1)))
            U_r = max(0, min(1, profile["U_r"] + random.uniform(-0.1,0.1)))
            U_e = max(0, min(1, profile["U_e"] + random.uniform(-0.05,0.05)))
            G = 0.4*U_c + 0.4*U_r + 0.2*U_e
            level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")
            samples = _mock(profile, 3, cat, level)
            all_s.extend(samples)
            ev_s = 1.2 * U_e * (1-U_c*0.5) - 3*0.15
            ev_r = 0.9 * (1-U_c*U_r) - 1.5*0.1
            if level == "low":
                action = "respond"
            elif ev_s > ev_r and U_e > 0.3:
                action = "search"
            else:
                action = "reason"
            action_seq.append(action)
            if action == "respond":
                break
            elif action == "reason":
                profile["U_c"] *= 0.7; profile["U_r"] *= 0.6
            elif action == "search":
                profile["U_e"] *= 0.4; profile["U_c"] *= 0.75
        tok = 50 + sum(len(s.split())*2 for s in all_s) + len(q.split())*5
        results.append({"correct": is_correct(all_s[0], golden, 0.4), "tokens": tok, "cost": tok*0.000002})
    variants.append(("AsymAgent (EV)", results))

    print(f"\n{'Strategy':<22} {'Accuracy':<10} {'Tokens':<10} {'Cost/q':<12} {'Acc/Token':<12}")
    print("-" * 66)
    points = []
    for name, res in variants:
        n = len(res)
        acc = sum(1 for r in res if r["correct"]) / n
        tok = sum(r["tokens"] for r in res) / n
        cost = sum(r["cost"] for r in res) / n
        at = acc / tok if tok else 0
        print(f"{name:<22} {acc:<10.3f} {tok:<10.0f} ${cost:<10.6f} {at:<12.6f}")
        points.append((tok, acc, name))

    print("\nPareto frontier (minimizing tokens, maximizing accuracy):")
    points.sort(key=lambda p: (p[1], -p[0]))  # sort by accuracy desc, tokens asc
    frontier = []
    best_tok = float("inf")
    for tok, acc, name in points:
        if tok < best_tok:
            frontier.append((tok, acc, name))
            best_tok = tok
    for tok, acc, name in frontier:
        print(f"  => {name:<22} acc={acc:.3f} tok={tok:.0f}")

    return variants


def run_calibration():
    print("\n\n" + "=" * 60)
    print("EXPERIMENTO D: CALIBRATION")
    print("=" * 60)

    from sklearn.metrics import confusion_matrix, classification_report
    import numpy as np

    y_true = []
    y_pred_low = []
    y_pred_med = []
    y_pred_high = []

    for item in BENCHMARK:
        cat = item["cat"]
        profile = UNCERTAINTY_PROFILES.get(cat, UNCERTAINTY_PROFILES["factual"])
        G = 0.4*profile["U_c"] + 0.4*profile["U_r"] + 0.2*profile["U_e"]
        level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")

        if cat in ("math", "factual"):
            true_action = "respond"
        elif cat in ("temporal", "regulatory"):
            true_action = "search"
        else:
            true_action = "reason"

        y_true.append(true_action)

        for threshold in [0.2, 0.3, 0.4]:
            if threshold == 0.2:
                l = "low" if G < 0.2 else ("medium" if G < 0.6 else "high")
                y_pred_low.append({"low":"respond","medium":"reason","high":"search"}[l])
            elif threshold == 0.3:
                l = level
                y_pred_med.append({"low":"respond","medium":"reason","high":"search"}[l])
            else:
                l = "low" if G < 0.4 else ("medium" if G < 0.8 else "high")
                y_pred_high.append({"low":"respond","medium":"reason","high":"search"}[l])

    labels = ["respond", "reason", "search"]

    for thresh_name, y_pred in [("threshold=0.2/0.6", y_pred_low),
                                  ("threshold=0.3/0.7", y_pred_med),
                                  ("threshold=0.4/0.8", y_pred_high)]:
        print(f"\n  Thresholds: {thresh_name}")
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        print(f"\n  Confusion Matrix:")
        print(f"  {'':>12} {'resp':>6} {'reas':>6} {'srch':>6}")
        for i, l in enumerate(labels):
            print(f"  {l:>10}  {cm[i][0]:6d} {cm[i][1]:>6d} {cm[i][2]:>6d}")

        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        total = len(y_true)
        print(f"\n  Accuracy: {correct}/{total} = {correct/total:.3f}")

    return y_true, y_pred_med


if __name__ == "__main__":
    random.seed(42)

    run_ablations()

    random.seed(42)
    run_pareto()

    random.seed(42)
    run_calibration()

    print("\n\n" + "=" * 60)
    print("EXPERIMENTOS COMPLETADOS")
    print("=" * 60)
