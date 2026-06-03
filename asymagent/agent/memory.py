import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional


class DecisionMemory:
    def __init__(self, path: Optional[str] = None):
        self.path = path or "decision_memory.json"
        self.entries: List[dict] = []
        self._load()

    def _load(self):
        p = Path(self.path)
        if p.exists():
            try:
                with open(p, encoding="utf-8") as f:
                    self.entries = json.load(f)
            except Exception:
                self.entries = []

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)

    def record(self, question: str, uncertainty: dict, action: str,
               round_num: int, outcome: dict):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "uncertainty": uncertainty,
            "action": action,
            "round": round_num,
            "outcome": outcome,
        }
        self.entries.append(entry)
        self._save()

    def get_stats(self) -> dict:
        if not self.entries:
            return {}
        total = len(self.entries)
        by_action = {}
        for e in self.entries:
            a = e["action"]
            by_action.setdefault(a, {"count": 0, "total_tokens": 0})
            by_action[a]["count"] += 1
            by_action[a]["total_tokens"] += e.get("outcome", {}).get("tokens", 0)
        return {
            "total_decisions": total,
            "by_action": by_action,
        }

    def get_policy_hint(self, question: str) -> Optional[str]:
        if not self.entries:
            return None
        for e in reversed(self.entries[-20:]):
            if e["uncertainty"].get("level") == "medium":
                return e["action"]
        return None
