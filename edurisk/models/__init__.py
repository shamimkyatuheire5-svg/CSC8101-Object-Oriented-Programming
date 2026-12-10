# registry for polymorphism
"""Model registry — new models plug in here without touching callers."""

from edurisk.models.base import PredictionModel
from edurisk.models.logistic import LogisticModel
from edurisk.models.random_forest import RandomForestModel
from edurisk.models.gradient_boosting import GradientBoostingModel

__all__ = [
    "PredictionModel", "LogisticModel", "RandomForestModel",
    "GradientBoostingModel",
]


def default_models() -> list[PredictionModel]:
    """Factory returning one fresh instance of each concrete model."""
    return [LogisticModel(), RandomForestModel(), GradientBoostingModel()]