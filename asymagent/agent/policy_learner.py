import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


class PolicyLearner:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or "learned_policy.pkl"
        self.model = None
        self.feature_names = ["G", "U_c", "U_r", "U_e", "question_length", "round_num"]

    def _check_sklearn(self):
        try:
            from sklearn.linear_model import LogisticRegression
            return True
        except ImportError:
            return False

    def _build_features(self, entries: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for e in entries:
            u = e.get("uncertainty", {})
            outcome = e.get("outcome", {})
            action = e.get("action", "respond")
            success = outcome.get("success", False)

            features = [
                u.get("G", 0.5),
                u.get("U_c", 0.5),
                u.get("U_r", 0.5),
                u.get("U_e", 0.0),
                len(e.get("question", "")),
                e.get("round", 1),
            ]
            X.append(features)

            if not success and action != "respond":
                y.append("respond")
            else:
                y.append(action)

        return np.array(X), np.array(y)

    def train(self, memory_entries: List[dict]):
        if not self._check_sklearn():
            print("  [Policy] sklearn not installed. Install with: pip install scikit-learn")
            return False

        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        X, y = self._build_features(memory_entries)
        if len(np.unique(y)) < 2 or len(X) < 10:
            print(f"  [Policy] Not enough data: {len(X)} samples, {len(np.unique(y))} classes")
            return False

        self.model = LogisticRegression(max_iter=1000)
        try:
            cv = min(5, len(np.unique(y)))
            if cv >= 2 and len(X) >= 10:
                scores = cross_val_score(self.model, X, y, cv=cv)
                print(f"  [Policy] Trained: CV accuracy={scores.mean():.3f} (+/- {scores.std():.3f})")
            else:
                print(f"  [Policy] Too few samples for CV ({len(X)}), fitting directly")
            self.model.fit(X, y)
            self._save()
            return True
        except Exception as e:
            print(f"  [Policy] Training failed: {e}")
            return False

    def predict(self, uncertainty: dict, question: str = "", round_num: int = 1) -> Optional[str]:
        if self.model is None:
            return None

        features = np.array([[
            uncertainty.get("G", 0.5),
            uncertainty.get("U_c", 0.5),
            uncertainty.get("U_r", 0.5),
            uncertainty.get("U_e", 0.0),
            len(question),
            round_num,
        ]])
        try:
            return self.model.predict(features)[0]
        except Exception:
            return None

    def _save(self):
        if self.model is not None:
            with open(self.model_path, "wb") as f:
                pickle.dump({"model": self.model, "features": self.feature_names}, f)

    def load(self, path: Optional[str] = None):
        p = Path(path or self.model_path)
        if p.exists():
            with open(p, "rb") as f:
                data = pickle.load(f)
                self.model = data["model"]
                self.feature_names = data.get("features", self.feature_names)
            return True
        return False
