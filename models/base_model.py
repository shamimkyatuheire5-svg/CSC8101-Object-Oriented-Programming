# Abstract base class (Abstraction)
"""
Abstract Base Class demonstrating the Abstraction pillar of OOP.
"""
from abc import ABC, abstractmethod

class PredictionModel(ABC):
    """Abstract contract that all concrete risk classifiers must implement."""

    @abstractmethod
    def fit(self, X, y):
        """Train the predictive model."""
        pass

    @abstractmethod
    def predict(self, X):
        """Generate binary predictions."""
        pass

    @abstractmethod
    def evaluate(self, X, y) -> dict:
        """Evaluate model performance returning standard metrics."""
        pass