"""Gradient-boosting classifier (unweighted; imbalance handled via threshold tuning)."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from edurisk.models.base import PredictionModel


class GradientBoostingModel(PredictionModel):
    def __init__(self, random_state: int = 42, n_estimators: int = 200):
        super().__init__("GradientBoosting", random_state)
        self.n_estimators = n_estimators

    def _build_estimator(self):
        return GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=0.1,
            max_depth=3,
            random_state=self.random_state,
        )

    def predict_proba(self, X):
        self._check_fitted()
        return self._estimator.predict_proba(X)

    def contributions(self, X):
        self._check_fitted()
        return self._estimator.feature_importances_ * X[0]