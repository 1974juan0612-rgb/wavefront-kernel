import numpy as np
import re
from difflib import SequenceMatcher
from typing import List


def evaluate_correctness(response: str, golden: str) -> float:
    if not golden:
        return 0.5
    r = response.lower().strip()
    g = golden.lower().strip()

    if g in r:
        return 1.0

    keywords = set(g.split())
    if keywords:
        matched = sum(1 for k in keywords if k in r)
        if matched / len(keywords) > 0.7:
            return 0.8

    nums_r = re.findall(r"-?\d+\.?\d*", r)
    nums_g = re.findall(r"-?\d+\.?\d*", g)
    if nums_r and nums_g and nums_r[-1] == nums_g[-1]:
        return 1.0

    return SequenceMatcher(None, r, g).ratio()


def is_correct(response: str, golden: str, threshold: float = 0.6) -> bool:
    return evaluate_correctness(response, golden) >= threshold


def compute_metrics(results: List[dict]) -> dict:
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    total_tokens = sum(r["tokens"] for r in results)
    total_cost = sum(r.get("cost", r["tokens"] * 0.000002) for r in results)

    metrics = {
        "total_questions": total,
        "correct": correct,
        "accuracy": correct / total if total else 0,
        "total_tokens": total_tokens,
        "avg_tokens": total_tokens / total if total else 0,
        "total_cost_usd": round(total_cost, 4),
        "avg_cost_usd": round(total_cost / total, 6) if total else 0,
        "accuracy_per_token": (correct / total) / (total_tokens / total) if total_tokens else 0,
        "cost_per_correct": round(total_cost / correct, 4) if correct else float("inf"),
    }

    by_cat = {}
    for r in results:
        c = r.get("category", "unknown")
        by_cat.setdefault(c, {"n": 0, "correct": 0, "tokens": 0, "cost": 0})
        by_cat[c]["n"] += 1
        by_cat[c]["correct"] += 1 if r["correct"] else 0
        by_cat[c]["tokens"] += r["tokens"]
        by_cat[c]["cost"] += r.get("cost", r["tokens"] * 0.000002)

    metrics["by_category"] = {
        c: {
            "accuracy": s["correct"] / s["n"],
            "avg_tokens": s["tokens"] / s["n"],
            "avg_cost": round(s["cost"] / s["n"], 6),
        }
        for c, s in sorted(by_cat.items())
    }

    by_action = {}
    for r in results:
        for a in r.get("actions", []):
            by_action.setdefault(a, {"n": 0, "correct": 0, "tokens": 0})
            by_action[a]["n"] += 1
            by_action[a]["correct"] += 1 if r["correct"] else 0
            by_action[a]["tokens"] += r["tokens"]

    metrics["by_action"] = {
        a: {
            "accuracy": s["correct"] / s["n"],
            "avg_tokens": s["tokens"] / s["n"],
        }
        for a, s in sorted(by_action.items())
    }

    return metrics


def print_metrics_table(metrics: dict, label: str = "BENCHMARK"):
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"  Accuracy:          {metrics['accuracy']:.3f} ({metrics['correct']}/{metrics['total_questions']})")
    print(f"  Total tokens:      {metrics['total_tokens']}")
    print(f"  Avg tokens:        {metrics['avg_tokens']:.0f}")
    print(f"  Total cost (USD):  ${metrics['total_cost_usd']:.4f}")
    print(f"  Cost per correct:  ${metrics['cost_per_correct']:.4f}")
    print(f"  Accuracy/token:    {metrics['accuracy_per_token']:.6f}")
    print()

    if metrics.get("by_category"):
        print("  By category:")
        for cat, s in metrics["by_category"].items():
            print(f"    {cat:12s}  acc={s['accuracy']:.3f}  tok={s['avg_tokens']:.0f}  cost=${s['avg_cost']:.6f}")

    if metrics.get("by_action"):
        print("\n  By action:")
        for a, s in metrics["by_action"].items():
            print(f"    {a:10s}  acc={s['accuracy']:.3f}  tok={s['avg_tokens']:.0f}")
