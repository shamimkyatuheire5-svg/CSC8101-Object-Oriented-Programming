# The ABC (Rubric 2: abstraction, template method)
"""Abstract PredictionModel — the single contract every classifier obeys.
Concrete subclasses implement `_build_estimator`, `predict_proba`, and
`contributions`; `fit`, `predict`, and `evaluate` are inherited."""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

from edurisk.exceptions import ModelNotFittedError


class PredictionModel(ABC):
    """Template method: subclasses provide the estimator and the two
    primitives; the base class implements the shared workflow."""

    def __init__(self, name: str, random_state: int = 42):
        self.name = name
        self.random_state = random_state
        self._estimator = None
        self._is_fitted = False

    # ---- abstract primitives ----------------------------------------
    @abstractmethod
    def _build_estimator(self):
        """Return a fresh scikit-learn estimator."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return array of shape (n, 2): [P(neg), P(pos)]."""

    @abstractmethod
    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Signed contribution of each feature to the positive-class score."""

    # ---- concrete workflow ------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "PredictionModel":
        if self._estimator is None:
            self._estimator = self._build_estimator()
        self._estimator.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, confusion_matrix,
        )
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        return {
            "model": self.name,
            "accuracy":  float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0)),
            "recall":    float(recall_score(y, y_pred, zero_division=0)),
            "f1":        float(f1_score(y, y_pred, zero_division=0)),
            "roc_auc":   float(roc_auc_score(y, y_proba)),
            "confusion": confusion_matrix(y, y_pred),
        }

    # ---- guards -----------------------------------------------------
    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ModelNotFittedError(
                f"{self.name} has not been fitted. Call fit() first."
            )

    def __repr__(self) -> str:
        state = "fitted" if self._is_fitted else "unfitted"
        return f"{self.__class__.__name__}(name={self.name!r}, {state})"