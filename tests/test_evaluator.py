"""Rubric 4: evaluator returns perfect scores on trivially separable data."""

import numpy as np
from edurisk.models.logistic import LogisticModel


def test_perfect_predictions():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (50, 3)), rng.normal(5, 1, (50, 3))])
    y = np.array([0] * 50 + [1] * 50)
    model = LogisticModel().fit(X, y)
    metrics = model.evaluate(X, y)
    assert metrics["accuracy"] > 0.98
    assert metrics["f1"] > 0.95
    assert metrics["recall"] > 0.95