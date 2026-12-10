# Comparison module (Rubric 3)
"""Model comparison + selection. Encapsulates metric aggregation so the
dashboard and the engine don't duplicate logic."""

from __future__ import annotations
import numpy as np

from edurisk.models.base import PredictionModel


class ModelComparison:
    """Trains, evaluates, and ranks models. Selection rule is configurable."""

    def __init__(self, models: list[PredictionModel]):
        self.models = models
        self.results: list[dict] = []
        self.best_name: str | None = None
        self.best_model: PredictionModel | None = None

    def run(self, X_train, y_train, X_test, y_test) -> "ModelComparison":
        self.results = []
        for m in self.models:
            m.fit(X_train, y_train)
            self.results.append(m.evaluate(X_test, y_test))
        return self

    def select_best(self, metric: str = "f1") -> dict:
        if not self.results:
            raise RuntimeError("Call run() before select_best().")
        best_idx = int(np.argmax([r[metric] for r in self.results]))
        self.best_model = self.models[best_idx]
        self.best_name = self.best_model.name
        return self.results[best_idx]

    def summary_frame(self):
        import pandas as pd
        cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc"]
        return pd.DataFrame([{k: r[k] for k in cols} for r in self.results])