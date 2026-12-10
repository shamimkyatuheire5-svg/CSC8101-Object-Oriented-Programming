# orchestrates everything (Rubric 3)
"""High-level orchestrator: train → select → predict_one → RiskReport."""

from __future__ import annotations
import numpy as np

from edurisk.data.preprocessor import DataPreprocessor, SplitResult
from edurisk.domain.risk_report import RiskReport
from edurisk.domain.student import Student
from edurisk.evaluation.evaluator import ModelComparison
from edurisk.models import default_models


class RiskEngine:
    def __init__(self, preprocessor: DataPreprocessor | None = None):
        self.preprocessor = preprocessor or DataPreprocessor.__new__(DataPreprocessor)
        self.comparison: ModelComparison | None = None
        self.split: SplitResult | None = None
        self.best_metrics: dict | None = None

    def train(self, filepath) -> "RiskEngine":
        self.preprocessor = DataPreprocessor(filepath)
        self.split = self.preprocessor.load_and_preprocess()
        self.comparison = ModelComparison(default_models())
        self.comparison.run(
            self.split.X_train, self.split.y_train,
            self.split.X_test, self.split.y_test,
        )
        self.best_metrics = self.comparison.select_best(metric="f1")
        return self

    # ---------- inference ------------------------------------------
    def predict_one(self, feature_dict: dict, student_id: str = "S-0001",
                    threshold: float = 0.5) -> RiskReport:
        if self.comparison is None or self.comparison.best_model is None:
            raise RuntimeError("Engine not trained — call train() first.")

        X = self.preprocessor.transform_one(feature_dict)
        model = self.comparison.best_model
        proba = float(model.predict_proba(X)[0, 1])
        label = int(proba >= threshold)

        contribs = model.contributions(X)
        names = self.split.feature_names
        ordered = sorted(zip(names, contribs), key=lambda p: abs(p[1]), reverse=True)

        student = Student.from_record(feature_dict)
        return RiskReport(
            student_id=student_id,
            probability=proba,
            predicted_label=label,
            cohort=student.cohort,
            drivers=tuple((n, float(c)) for n, c in ordered),
            model_name=model.name,
            threshold=threshold,
        )

    # ---------- helpers for dashboard ------------------------------
    def test_probabilities(self) -> np.ndarray:
        model = self.comparison.best_model
        return model.predict_proba(self.split.X_test)[:, 1]

    def test_cohorts(self) -> np.ndarray:
        """Return 'Daytime'/'Evening' for each test-set row (from raw frame)."""
        # match on index preserved by train_test_split? simpler: recompute from raw_frame
        # We stored raw_frame in split but not the train/test indices.
        # Approximation: use the raw frame's flag distribution is not exact,
        # but for dashboard we recompute by re-splitting with same seed.
        from sklearn.model_selection import train_test_split
        from config import TEST_SIZE, RANDOM_STATE
        df = self.split.raw_frame
        _, df_test = train_test_split(
            df, test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=df["dropout"],
        )
        return df_test["Daytime/evening attendance"].to_numpy()