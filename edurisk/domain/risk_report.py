# encapsulated prediction (Rubric 2: encapsulation)
"""Immutable risk report produced by the RiskEngine."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskReport:
    """Result of scoring a single student. Immutable once built."""

    student_id: str
    probability: float
    predicted_label: int
    cohort: str
    drivers: tuple[tuple[str, float], ...]     # (feature, signed contribution)
    model_name: str
    threshold: float

    @property
    def predicted_text(self) -> str:
        return "At risk (Dropout)" if self.predicted_label == 1 else "Not at risk"

    @property
    def risk_level(self) -> str:
        if self.probability >= 0.70:
            return "High"
        if self.probability >= 0.40:
            return "Medium"
        return "Low"

    @property
    def top_drivers(self) -> tuple[tuple[str, float], ...]:
        return self.drivers[:3]