"""Logistic-regression probe on frozen embeddings.

Saved as plain numbers (npz + json), never pickle: a pickle downloaded from the Hub can execute code on load.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

from .stats import bacc


def fit(X, y, C) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=10000).fit(X, y)


def tune_c(Xtr, ytr, Xva, yva, grid) -> tuple[float, dict]:
    scores = {float(C): bacc(yva, fit(Xtr, ytr, C).predict(Xva)) for C in grid}
    best = max(scores, key=lambda c: (scores[c], -abs(np.log10(c))))  # ties -> closest to C=1
    return best, scores


class LinearProbe:
    """Numpy-only inference object; what the service loads."""

    def __init__(self, w: np.ndarray, b: float, meta: dict):
        self.w, self.b, self.meta = np.asarray(w, np.float32), float(b), meta

    @classmethod
    def from_sklearn(cls, m: LogisticRegression, meta: dict):
        return cls(m.coef_[0], m.intercept_[0], meta)

    def p_tank(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(np.asarray(X, np.float32) @ self.w + self.b)))

    def predict(self, X) -> np.ndarray:
        return (self.p_tank(X) >= 0.5).astype(int)

    def save(self, d: str | Path) -> None:
        d = Path(d); d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "probe.npz", w=self.w, b=np.array([self.b], np.float32))
        (d / "probe_meta.json").write_text(json.dumps(self.meta, indent=2, default=str))

    @classmethod
    def load(cls, d: str | Path):
        d = Path(d)
        z = np.load(d / "probe.npz", allow_pickle=False)
        return cls(z["w"], float(z["b"][0]), json.loads((d / "probe_meta.json").read_text()))
