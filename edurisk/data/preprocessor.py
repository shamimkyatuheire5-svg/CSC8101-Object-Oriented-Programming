# pipeline + feature engineering
"""Data preprocessing: schema validation, target derivation, feature
engineering, stratified split, and scaling via ColumnTransformer."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    FEATURE_COLS, ENGINEERED_COLS, BINARY_COLS, CONTINUOUS_COLS,
    TARGET_RAW, TARGET_DERIVED, POSITIVE_LABEL, RANDOM_STATE, TEST_SIZE,
)
from edurisk.data.loader import StudentDataLoader
from edurisk.exceptions import SchemaError


@dataclass(frozen=True)
class SplitResult:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    raw_frame: pd.DataFrame        # kept for dashboard cohort analysis


class DataPreprocessor:
    """Encapsulates ingestion, validation, engineering, splitting, scaling."""

    def __init__(self, filepath):
        self.loader = StudentDataLoader(filepath)
        self._transformer: ColumnTransformer | None = None
        self._feature_names: tuple[str, ...] = ()

    # ------------------------------------------------------------------ API
    def load_and_preprocess(self) -> SplitResult:
        df = self.loader.load()
        df = self._validate_and_clean(df)
        df = self._engineer(df)

        X = df[list(FEATURE_COLS) + list(ENGINEERED_COLS)].copy()
        y = df[TARGET_DERIVED].to_numpy()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        self._transformer = ColumnTransformer(
            transformers=[
                ("std", StandardScaler(), list(CONTINUOUS_COLS)),
                ("pass", "passthrough", list(BINARY_COLS)),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        X_train_arr = self._transformer.fit_transform(X_train)
        X_test_arr = self._transformer.transform(X_test)
        self._feature_names = tuple(self._transformer.get_feature_names_out())

        return SplitResult(
            X_train=X_train_arr, X_test=X_test_arr,
            y_train=y_train, y_test=y_test,
            feature_names=self._feature_names,
            raw_frame=df,
        )

    def transform_one(self, feature_dict: dict) -> np.ndarray:
        """Transform a single raw feature dictionary for inference."""
        if self._transformer is None:
            raise SchemaError("Preprocessor has not been fitted yet.")
        missing = [c for c in FEATURE_COLS if c not in feature_dict]
        if missing:
            raise SchemaError(f"Missing input features: {missing}")
        row = pd.DataFrame([feature_dict])
        row = self._engineer(row)
        X = row[list(FEATURE_COLS) + list(ENGINEERED_COLS)]
        return self._transformer.transform(X)

    def get_defaults(self) -> dict:
        """Median/mode defaults for dashboard form population."""
        df = self.loader.load()
        df.columns = [c.strip() for c in df.columns]
        defaults = {}
        for c in FEATURE_COLS:
            series = df[c]
            defaults[c] = float(series.median()) if series.dtype != object else float(series.mode().iloc[0])
        # Cast binaries to int
        for c in BINARY_COLS:
            defaults[c] = int(round(defaults[c]))
        return defaults

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    # --------------------------------------------------------- internals
    @staticmethod
    def _validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
        required = list(FEATURE_COLS) + [TARGET_RAW]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise SchemaError(
                f"Missing required columns: {missing}. "
                f"Got {len(df.columns)} columns — check delimiter/encoding."
            )
        df = df.dropna(subset=required).copy()
        df[TARGET_DERIVED] = (
            df[TARGET_RAW].astype(str).str.strip().eq(POSITIVE_LABEL).astype(int)
        )
        if df[TARGET_DERIVED].nunique() < 2:
            raise SchemaError("Target column has only one class — check parsing.")
        return df

    @staticmethod
    def _engineer(df: pd.DataFrame) -> pd.DataFrame:
        """Create engagement proxies + grade trend."""
        df = df.copy()
        df["approval_ratio_1"] = (
            df["Curricular units 1st sem (approved)"] /
            df["Curricular units 1st sem (enrolled)"].replace(0, np.nan)
        ).fillna(0.0)
        df["approval_ratio_2"] = (
            df["Curricular units 2nd sem (approved)"] /
            df["Curricular units 2nd sem (enrolled)"].replace(0, np.nan)
        ).fillna(0.0)
        df["grade_delta"] = (
            df["Curricular units 2nd sem (grade)"] -
            df["Curricular units 1st sem (grade)"]
        )
        df["total_approved"] = (
            df["Curricular units 1st sem (approved)"] +
            df["Curricular units 2nd sem (approved)"]
        )
        return df