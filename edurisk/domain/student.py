# Student hierarchy (Rubric 2: inheritance, polymorphism)
"""Student domain model. Demonstrates inheritance + polymorphism by
distinguishing students by attendance mode (the cohort field available
in the UCI 697 dataset)."""

from __future__ import annotations
from abc import ABC, abstractmethod


class Student(ABC):
    """Abstract base for a single student record."""

    def __init__(self, record: dict):
        self._record = dict(record)

    @property
    @abstractmethod
    def cohort(self) -> str:
        ...

    @property
    @abstractmethod
    def risk_context(self) -> str:
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(cohort={self.cohort!r})"

    @staticmethod
    def from_record(record: dict) -> "Student":
        """Factory: choose concrete subclass from the attendance flag."""
        flag = int(record.get("Daytime/evening attendance", 1))
        return DaytimeStudent(record) if flag == 1 else EveningStudent(record)


class DaytimeStudent(Student):
    @property
    def cohort(self) -> str:
        return "Daytime"

    @property
    def risk_context(self) -> str:
        return "Daytime attendance cohort — typically younger, on-campus cohort."


class EveningStudent(Student):
    @property
    def cohort(self) -> str:
        return "Evening"

    @property
    def risk_context(self) -> str:
        return ("Evening attendance cohort — often working students; "
                "higher baseline risk in this dataset.")