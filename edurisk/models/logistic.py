"""Logistic-regression classifier with balanced class weights."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from edurisk.models.base import PredictionModel


class LogisticModel(PredictionModel):
    def __init__(self, random_state: int = 42, max_iter: int = 2000):
        super().__init__("LogisticRegression", random_state)
        self.max_iter = max_iter

    def _build_estimator(self):
        return LogisticRegression(
            max_iter=self.max_iter,
            class_weight="balanced",
            random_state=self.random_state,
        )

    def predict_proba(self, X):
        self._check_fitted()
        return self._estimator.predict_proba(X)

    def contributions(self, X):
        """For logistic, signed contribution = coef * scaled_feature."""
        self._check_fitted()
        coef = self._estimator.coef_[0]
        return coef * X[0]