import json
import os
import random
import sys
from pathlib import Path

ROOT = str(Path(__file__).parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from asymagent import AsymAgent, AgentConfig


def detect_mode() -> str:
    """Detect available API and return mode: 'openai', 'anthropic', 'gemini', or 'mock'."""
    for var, model in [
        ("OPENAI_API_KEY", "gpt-4o-mini"),
        ("ANTHROPIC_API_KEY", "claude-3-haiku-20240307"),
        ("GEMINI_API_KEY", "gemini/gemini-2.0-flash"),
    ]:
        key = os.environ.get(var, "")
        if key and len(key) > 10 and key != "sk-placeholder":
            try:
                import litellm
                resp = litellm.completion(
                    model=model,
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=5,
                    api_key=key,
                )
                if resp and resp.choices:
                    return var.replace("_API_KEY", "").lower()
            except Exception:
                pass
    return "mock"


def make_config(mode: str) -> AgentConfig:
    model_map = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-haiku-20240307",
        "gemini": "gemini/gemini-2.0-flash",
    }
    if mode == "mock":
        return AgentConfig(
            verbose=False, llm_model="mock",
            use_web_search=False, use_llm_classifier=False,
            memory_path=None,
        )
    if mode == "local":
        return AgentConfig(
            verbose=True,
            llm_model="models/qwen2.5-0.5b",
            local=True,
            use_web_search=True,
            use_llm_classifier=False,
            memory_path="run_memory_local.json",
        )
    return AgentConfig(
        verbose=False,
        llm_model=model_map.get(mode, "gpt-4o-mini"),
        use_web_search=True,
        use_llm_classifier=True,
        memory_path="run_memory.json",
    )


def run_benchmark(config: AgentConfig) -> dict:
    """Run the 86-question benchmark with either real or mock agent."""
    if config.llm_model == "mock":
        return _run_mock_benchmark()
    return _run_real_benchmark(config)


# ── REAL ──────────────────────────────────────────────────

def _find_golden(q: str) -> str:
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_v2 import GOLDEN_ANSWERS
    ql = q.lower().strip("?").strip()
    for key, val in GOLDEN_ANSWERS.items():
        if key.lower() in ql:
            return val
    return ""

def _real_evaluate(response: str, golden: str) -> bool:
    from benchmark_v2 import is_correct
    return is_correct(response, golden, threshold=0.4)

def _run_real_benchmark(config: AgentConfig) -> dict:
    from benchmark_v2 import BENCHMARK

    agent = AsymAgent(config)
    results = []

    for i, item in enumerate(BENCHMARK):
        q = item["q"]
        cat = item["cat"]
        golden = _find_golden(q)
        result = agent.run(q)
        actions = [a["action"] for a in result["action_log"]]
        correct = _real_evaluate(result["response"], golden)
        cost = result["total_tokens"] * 0.000002

        results.append({
            "question": q, "category": cat, "correct": correct,
            "actions": actions, "rounds": result["rounds"],
            "tokens": result["total_tokens"], "cost": cost,
            "search_attempts": result.get("search_attempts", 0),
        })

        print(f"  [{i+1}/{len(BENCHMARK)}] {actions} acc={correct} tok={result['total_tokens']}")

    return _summarize(results)


# ── MOCK ──────────────────────────────────────────────────

def _mock_generate(cat: str, level: str, n: int):
    pool = {
        "math": {"low": ["4.", "El resultado es 4.", "4", "La respuesta es 4."],
                 "medium": ["12.", "La raiz cuadrada de 144 es 12.", "144 = 12^2", "El resultado es 12."]},
        "factual": {"low": ["Paris.", "La capital de Francia es Paris.", "Es Paris.", "Paris es la capital."],
                    "medium": ["Gabriel Garcia Marquez.", "El autor es Garcia Marquez.",
                               "Cien Anos de Soledad es de Garcia Marquez.", "Lo escribio Gabriel Garcia Marquez."]},
        "science": {"low": ["Convierte CO2 y agua en glucosa usando luz solar.", "Produce glucosa a partir de CO2 y luz."],
                    "medium": ["La fotosintesis ocurre en cloroplastos. La luz excita clorofila generando ATP y NADPH que convierten CO2 en glucosa.", "Fase luminica produce ATP y NADPH, fase oscura fija CO2 a glucosa."]},
        "temporal": {"high": ["No tengo acceso a informacion en tiempo real. Consulta una fuente actualizada.", "No puedo proporcionar el dato actual, mi conocimiento no esta actualizado."]},
        "regulatory": {"high": ["Las leyes cambian frecuentemente. Consulta el boletin oficial.", "Verifica fuentes oficiales, esta informacion puede haber cambiado."]},
    }
    p = pool.get(cat, pool["factual"]).get(level, ["Respuesta."])
    if not p:
        p = ["Dato no disponible."]
    return (p * (n + 1))[:n]


def _run_mock_benchmark() -> dict:
    from copy import deepcopy
    sys.path.insert(0, str(Path(__file__).parent))
    from benchmark_v2 import BENCHMARK, is_correct

    def _mock_evaluate(r, g):
        return is_correct(r, g, threshold=0.4)

    PROFILES = {
        "math": {"U_c": 0.10, "U_r": 0.05, "U_e": 0.00},
        "factual": {"U_c": 0.15, "U_r": 0.10, "U_e": 0.00},
        "science": {"U_c": 0.40, "U_r": 0.35, "U_e": 0.05},
        "temporal": {"U_c": 0.80, "U_r": 0.70, "U_e": 0.90},
        "regulatory": {"U_c": 0.70, "U_r": 0.60, "U_e": 0.80},
    }

    results = []
    for item in BENCHMARK:
        q, cat = item["q"], item["cat"]
        golden = _find_golden(q)
        profile = deepcopy(PROFILES.get(cat, PROFILES["factual"]))
        round_num = 0
        actions = []
        all_s = []
        response = ""
        alpha, beta, gamma = 0.4, 0.4, 0.2

        for r in range(1, 6):
            round_num = r
            U_c = max(0, min(1, profile["U_c"] + random.uniform(-0.1, 0.1)))
            U_r = max(0, min(1, profile["U_r"] + random.uniform(-0.1, 0.1)))
            U_e = max(0, min(1, profile["U_e"] + random.uniform(-0.05, 0.05)))
            G = alpha * U_c + beta * U_r + gamma * U_e
            level = "low" if G < 0.3 else ("medium" if G < 0.7 else "high")
            samples = _mock_generate(cat, level, 3)
            all_s.extend(samples)

            ev_s = 1.2 * U_e * (1 - U_c * 0.5) - 3 * 0.15
            ev_r = 0.9 * (1 - U_c * U_r) - 1.5 * 0.1

            if level == "low":
                action = "respond"
            elif ev_s > ev_r and U_e > 0.3:
                action = "search"
            else:
                action = "reason"

            actions.append(action)
            if action == "respond":
                response = samples[0]
                break
            elif action == "reason":
                profile["U_c"] *= 0.7
                profile["U_r"] *= 0.6
            elif action == "search":
                profile["U_e"] *= 0.4
                profile["U_c"] *= 0.75

        if not response and all_s:
            response = all_s[0]

        tokens = 50 + sum(len(s.split()) * 2 for s in all_s) + len(q.split()) * 5
        correct = _mock_evaluate(response, golden)

        results.append({
            "question": q, "category": cat, "correct": correct,
            "actions": actions, "rounds": round_num,
            "tokens": tokens, "cost": tokens * 0.000002,
            "search_attempts": sum(1 for a in actions if a == "search"),
        })

        print(f"  [{len(results)}/86] {actions} acc={correct} tok={tokens}")

    return _summarize(results)


# ── COMMON ────────────────────────────────────────────────

def _summarize(results: list) -> dict:
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    toks = sum(r["tokens"] for r in results)
    cost = sum(r["cost"] for r in results)

    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"n": 0, "ok": 0, "tok": 0})
        by_cat[c]["n"] += 1
        by_cat[c]["ok"] += 1 if r["correct"] else 0
        by_cat[c]["tok"] += r["tokens"]

    by_action = {}
    for r in results:
        for a in r.get("actions", []):
            by_action.setdefault(a, {"n": 0, "ok": 0, "tok": 0})
            by_action[a]["n"] += 1
            by_action[a]["ok"] += 1 if r["correct"] else 0
            by_action[a]["tok"] += r["tokens"]

    return {
        "results": results,
        "total": total, "correct": correct,
        "accuracy": correct / total,
        "avg_tokens": toks / total,
        "total_cost": round(cost, 4),
        "avg_cost": round(cost / total, 6),
        "by_category": {c: {"accuracy": s["ok"] / s["n"], "avg_tokens": s["tok"] / s["n"]}
                        for c, s in by_cat.items()},
        "by_action": {a: {"accuracy": s["ok"] / s["n"], "avg_tokens": s["tok"] / s["n"]}
                      for a, s in by_action.items()},
    }


def print_report(summary: dict, label: str = "BENCHMARK"):
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"  Accuracy:      {summary['accuracy']:.3f} ({summary['correct']}/{summary['total']})")
    print(f"  Avg tokens:    {summary['avg_tokens']:.0f}")
    print(f"  Total cost:    ${summary['total_cost']:.4f}")
    print(f"  Avg cost/q:    ${summary['avg_cost']:.6f}")
    print(f"\n  By category:")
    for c, s in summary["by_category"].items():
        print(f"    {c:12s}  acc={s['accuracy']:.3f}  tok={s['avg_tokens']:.0f}")
    print(f"\n  By action:")
    for a, s in summary["by_action"].items():
        print(f"    {a:10s}  acc={s['accuracy']:.3f}  tok={s['avg_tokens']:.0f}")


def run_experiments():
    """Run ablation, pareto, and calibration experiments."""
    print("\n\n--- Experiments require mock mode ---")
    sys.path.insert(0, str(Path(__file__).parent))
    from experiments import run_ablations, run_pareto, run_calibration
    run_ablations()
    run_pareto()
    run_calibration()


def save_results(summary: dict, path: str = "run_results.json"):
    clean = {
        "mode": summary.get("mode", "unknown"),
        "accuracy": summary["accuracy"],
        "avg_tokens": summary["avg_tokens"],
        "total_cost": summary["total_cost"],
        "avg_cost": summary["avg_cost"],
        "correct": summary["correct"],
        "total": summary["total"],
        "by_category": summary["by_category"],
        "by_action": summary["by_action"],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "mock", "openai", "anthropic", "gemini", "local"], default="auto")
    parser.add_argument("--experiments", action="store_true", help="Run ablation/pareto/calibration")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = detect_mode()

    print(f"Mode: {mode.upper()}")
    print()

    if mode == "mock":
        config = make_config("mock")
        random.seed(42)
        summary = run_benchmark(config)
        summary["mode"] = "mock"
        print_report(summary, "BENCHMARK (mock)")
        save_results(summary, "run_results_mock.json")

        if args.experiments:
            random.seed(42)
            run_experiments()
    elif mode == "local":
        config = make_config("local")
        print(f"Using local model: {config.llm_model}")
        summary = run_benchmark(config)
        summary["mode"] = "local"
        print_report(summary, "BENCHMARK (local)")
        save_results(summary, "run_results_local.json")
    else:
        config = make_config(mode)
        print(f"Using model: {config.llm_model}")
        summary = run_benchmark(config)
        summary["mode"] = mode
        print_report(summary, f"BENCHMARK ({mode})")
        save_results(summary, f"run_results_{mode}.json")


if __name__ == "__main__":
    main()
