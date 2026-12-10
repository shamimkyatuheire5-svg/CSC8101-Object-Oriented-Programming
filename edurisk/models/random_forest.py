"""Random-forest classifier with balanced class weights."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from edurisk.models.base import PredictionModel


class RandomForestModel(PredictionModel):
    def __init__(self, random_state: int = 42, n_estimators: int = 300):
        super().__init__("RandomForest", random_state)
        self.n_estimators = n_estimators

    def _build_estimator(self):
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )

    def predict_proba(self, X):
        self._check_fitted()
        return self._estimator.predict_proba(X)

    def contributions(self, X):
        """Signed heuristic: global importance * scaled feature value."""
        self._check_fitted()
        return self._estimator.feature_importances_ * X[0]